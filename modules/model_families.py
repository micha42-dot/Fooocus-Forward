import os
import pickle
from threading import Lock
from math import gcd
from stat import S_ISREG

from modules.model_paths import get_file_from_folder_list
from modules.model_signature import file_signature


FAMILY_SD1 = 'sd1'
FAMILY_SD2 = 'sd2'
FAMILY_SDXL = 'sdxl'
FAMILY_UNKNOWN = 'unknown'

_CONTEXT_DIM_TO_FAMILY = {
    768: FAMILY_SD1,
    1024: FAMILY_SD2,
    1280: FAMILY_SDXL,
    2048: FAMILY_SDXL,
}


def family_from_context_dimensions(context_dimensions):
    families = {
        _CONTEXT_DIM_TO_FAMILY[dimension]
        for dimension in context_dimensions
        if dimension in _CONTEXT_DIM_TO_FAMILY
    }
    if len(families) == 1:
        return families.pop()
    return FAMILY_UNKNOWN


def _is_unet_cross_attention_key(key):
    return (
        key.endswith('attn2.to_k.weight')
        and any(section in key for section in (
            'input_blocks.',
            'middle_block.',
            'output_blocks.',
            'down_blocks.',
            'mid_block.',
            'up_blocks.',
        ))
    )


def _read_safetensors_context_dimensions(checkpoint_path):
    from safetensors import SafetensorError, safe_open

    dimensions = set()
    try:
        with safe_open(checkpoint_path, framework='np') as checkpoint:
            for key in checkpoint.keys():
                if not _is_unet_cross_attention_key(key):
                    continue
                shape = checkpoint.get_slice(key).get_shape()
                if len(shape) == 2:
                    dimensions.add(int(shape[1]))
    except SafetensorError:
        return set()
    return dimensions


def _read_torch_context_dimensions(checkpoint_path):
    import warnings

    import torch

    load_options = {
        'map_location': 'meta',
        'weights_only': True,
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            checkpoint = torch.load(checkpoint_path, mmap=True, **load_options)
    except RuntimeError:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            checkpoint = torch.load(checkpoint_path, **load_options)

    state_dict = checkpoint.get('state_dict', checkpoint)
    if not isinstance(state_dict, dict):
        return set()

    dimensions = set()
    for key, value in state_dict.items():
        if not _is_unet_cross_attention_key(key):
            continue
        shape = getattr(value, 'shape', ())
        if len(shape) == 2:
            dimensions.add(int(shape[1]))
    return dimensions


# One entry per file. A fixed-size LRU thrashes when the menu is walked
# in order and the catalog contains just one more entry than the limit.
_family_cache = {}
_family_lock = Lock()


def prune_checkpoint_cache(names, folders):
    """Prune the previous catalog without walking or opening model files again."""
    if not isinstance(folders, (tuple, list)):
        folders = [folders]
    # Direct callers can supply an 8.3 Windows path or a linked root, while
    # the model picker resolves the same directory to its canonical name.
    roots = {os.path.normcase(resolve(folder)) for folder in folders
             for resolve in (os.path.abspath, os.path.realpath)}
    live = {os.path.normcase(os.path.normpath(os.path.join(root, name)))
            for root in roots for name in names}
    with _family_lock:
        for path in _family_cache.keys() - live:
            del _family_cache[path]


def _read_family(checkpoint_path):
    try:
        if checkpoint_path.lower().endswith('.safetensors'):
            dimensions = _read_safetensors_context_dimensions(checkpoint_path)
        elif checkpoint_path.lower().endswith(('.ckpt', '.pt', '.pth', '.bin')):
            dimensions = _read_torch_context_dimensions(checkpoint_path)
        else:
            return FAMILY_UNKNOWN
    except (EOFError, OSError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError):
        return FAMILY_UNKNOWN
    return family_from_context_dimensions(dimensions)


def detect_checkpoint_family(checkpoint_path):
    if not checkpoint_path:
        return FAMILY_UNKNOWN
    try:
        stat = os.stat(checkpoint_path)
        if not S_ISREG(stat.st_mode):
            return FAMILY_UNKNOWN
        path = os.path.abspath(checkpoint_path)
        key = os.path.normcase(path)
        signature = file_signature(path, stat)
        with _family_lock:
            cached = _family_cache.get(key)
        if cached and cached[0] == signature:
            return cached[1]
        family = _read_family(path)
        # Disk access stays outside the lock. A file being replaced during
        # inspection must not poison the next refresh.
        if signature != file_signature(path):
            return FAMILY_UNKNOWN
        with _family_lock:
            _family_cache[key] = (signature, family)
        return family
    except (OSError, ValueError):
        return FAMILY_UNKNOWN


def detect_model_family(model_name, checkpoint_paths):
    if not model_name or not checkpoint_paths:
        return FAMILY_UNKNOWN

    checkpoint_path = get_file_from_folder_list(model_name, checkpoint_paths)
    return detect_checkpoint_family(checkpoint_path)


def resolution_choices(values):
    """Keep the original API values and put the radios in keyboard navigation order."""
    landscape, portrait, square = [], [], []
    for value in values:
        size = value.split()[0]
        width, height = map(int, size.split('×'))
        group = landscape if width > height else portrait if height > width else square
        divisor = gcd(width, height)
        group.append((f'{size} · {width // divisor}:{height // divisor}', value))
    return landscape + portrait + square


def choose_resolution(current_value, choices, preferred_value):
    if current_value in choices:
        return current_value
    if preferred_value in choices:
        return preferred_value
    return choices[0]
