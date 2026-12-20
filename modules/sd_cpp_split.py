"""Local split weights for the pinned stable-diffusion.cpp Z-Image Turbo and FLUX.2 Klein 4B recipes."""
import os
from pathlib import Path
import stat
from stat import S_ISREG
import re
import struct

from modules.model_signature import inspect_header
from modules.sd_cpp import BackendError, FLUX3_KLEIN, FLUX_BACKENDS, FLUX_KLEIN, KREA_TURBO, REFERENCE_BACKENDS, SPLIT_BACKENDS, Z_IMAGE

# Match the published leejet, unsloth and Comfy-Org filenames. Never offer an
# arbitrary SD checkpoint, the non-distilled Z-Image base or a control adapter.
_Z_IMAGE = (
    ('Z-Image Turbo', 'diffusion_models', r'zimageturbo.*', 'z_image_turbo-Q4_K.gguf'),
    ('Qwen3 4B', 'text_encoders', r'qwen34b.*', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'),
    ('FLUX VAE', 'vae', r'(ae|flux1?ae|flux1?vae).*', 'ae.safetensors'),
)


_FLUX = (
    ('FLUX.2 Klein 4B', 'diffusion_models', r'flux2klein4b(?!.*base).*', 'flux-2-klein-4b-Q4_0.gguf'),
    ('Qwen3 4B', 'text_encoders', r'qwen34b(?!.*(instruct|thinking)).*', 'Qwen3-4B-Q4_K_M.gguf'),
    ('FLUX.2 VAE', 'vae', r'flux2(ae|vae).*', 'flux2-vae.safetensors'),
)
_FLUX3 = (
    ('FLUX.3 Image Klein', 'diffusion_models', r'flux3imageklein(?!.*base).*', 'flux3-image-klein-Q4_K.gguf'),
    ('Qwen3-VL 4B', 'text_encoders', r'qwen3vl4b.*', 'Qwen3VL-4B-Instruct-Q4_K_M.gguf'),
    _FLUX[2],
)
_KREA = (
    ('Krea 2 Turbo', 'diffusion_models', r'krea2turbo.*', 'Krea-2-Turbo-Q4_K_M.gguf'),
    _FLUX3[1],
    ('Wan 2.1 VAE', 'vae', r'wan21vae.*', 'wan_2.1_vae.safetensors'),
)
_SLOTS = {Z_IMAGE: _Z_IMAGE, FLUX_KLEIN: _FLUX, FLUX3_KLEIN: _FLUX3, KREA_TURBO: _KREA}
VISION_FILES = ('mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf', 'mmproj-Qwen3VL-4B-Instruct-F16.gguf')


def _matches_any(path, slot, backends):
    suffixes = ('.safetensors', '.sft') if slot == 2 else ('.safetensors', '.gguf')
    if path.suffix.lower() not in suffixes:
        return False
    stem = re.sub(r'[^a-z0-9]', '', path.stem.lower())
    return (not any(word in stem for word in ('lora', 'control', 'patch', 'mmproj'))
            and any(re.fullmatch(_SLOTS[backend][slot][2], stem) for backend in backends))


def _matches(name, slot, backend):
    return _matches_any(Path(name), slot, (backend,))


def model_folders(config):
    return (config.paths_diffusion_models, config.paths_text_encoders,
            getattr(config, 'paths_z_image_vae', [config.path_vae]))


def _compatible_path(path, slot, backend, matches=None):
    if matches is None:
        from modules.sd_cpp_downloads import CatalogIndex
        matches = CatalogIndex(slot, (backend,)).matches(path, path.stat())
    match = matches.get(backend)
    if match is not None:
        return match
    if not _matches(path.name, slot, backend):
        return False
    if path.suffix.lower() == '.gguf':
        return bool(_check_header(path, slot, backend))
    # Filenames and catalog matches above are family-specific. The tensor
    # layouts below are shared for Qwen encoders and the two FLUX VAEs.
    if slot == 1:
        backend = Z_IMAGE
    elif slot == 2 and backend in FLUX_BACKENDS:
        backend = FLUX_KLEIN
    return inspect_header(path, _check_header, slot, backend)


def _weight_candidates(root, slot, catalog, backends):
    # On Windows, directory entries already include sizes. Avoid opening
    # every unrelated weight twice for stat and symlink checks. Use a fresh
    # Path.stat() below for real candidates, including file IDs on Windows.
    pending = [root]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            # Windows junctions can point back into the parent tree.
                            # The configured root itself may still be a junction.
                            if os.name == 'nt' and getattr(entry.stat(follow_symlinks=False), 'st_reparse_tag', 0) == (
                                    stat.IO_REPARSE_TAG_MOUNT_POINT):
                                continue
                            pending.append(entry.path)
                            continue
                        if not entry.name.lower().endswith(('.gguf', '.safetensors', '.sft')):
                            continue
                        path = Path(entry.path)
                        suffix = path.suffix.lower()
                        if not suffix:
                            continue
                        if ((entry.stat().st_size, suffix) not in catalog.by_size and not entry.is_symlink()
                                and not _matches_any(path, slot, backends)):
                            continue
                        yield path
                    except OSError:
                        continue
        except OSError:
            continue


def scan(config, backends=SPLIT_BACKENDS, *, slots=(0, 1, 2)):
    """One snapshot per refresh. Keep the first valid copy across search roots."""
    from modules.sd_cpp_downloads import CatalogIndex
    index = {backend: [{}, {}, {}] for backend in backends}
    folders = model_folders(config)
    for slot in slots:
        roots = folders[slot]
        catalog = CatalogIndex(slot, index)
        for root in dict.fromkeys(Path(folder).resolve() for folder in roots):
            for path in _weight_candidates(root, slot, catalog, index):
                try:
                    resolved = path.resolve()
                    if not resolved.is_relative_to(root) or resolved.suffix.lower() != path.suffix.lower():
                        continue
                    info = resolved.stat()
                    if not S_ISREG(info.st_mode):
                        continue
                    name = str(path.relative_to(root))
                    matches = catalog.matches(resolved, info)
                    for backend, rows in index.items():
                        if name not in rows[slot] and _compatible_path(resolved, slot, backend, matches):
                            rows[slot][name] = resolved
                except (OSError, ValueError, RuntimeError, struct.error, IndexError):
                    continue
    for backend, rows in index.items():
        for slot, files in enumerate(rows):
            preferred = _SLOTS[backend][slot][3].lower()
            names = sorted(files, key=lambda n: (Path(n).name.lower() != preferred, n.lower()))
            rows[slot] = {name: files[name] for name in names}
    return index


def choices(config, backend=Z_IMAGE, index=None):
    if index is None:
        index = scan(config, (backend,))
    return [list(files) for files in index[backend]]


class ImportChoices:
    """Share local choices between metadata resolution and UI updates for one import."""

    def __init__(self, config):
        self.config = config
        self._models = {}
        self._loras = {}

    def models(self, backend, second=None):
        if backend not in self._models:
            families = (backend, second) if second and second != backend else (backend,)
            index = scan(self.config, families) if len(families) > 1 else None
            for family in families:
                self._models[family] = choices(self.config, family, index)
        return self._models[backend]

    def loras(self, backend):
        if backend not in self._loras:
            self._loras[backend] = lora_choices(self.config.lora_filenames, backend)
        return self._loras[backend]


def initial_backend(config, index=None):
    # Prefer a complete set. If a file is missing, let the UI show which slot.
    partial = None
    if index is None:
        index = scan(config)
    for backend, rows in index.items():
        if all(rows):
            return backend
        if rows[0] and not partial:
            partial = backend
    return partial


def _check_header(path, slot, backend):
    if path.suffix.lower() == '.gguf':
        with path.open('rb') as f:
            magic, version, tensors, fields = struct.unpack('<4sIQQ', f.read(24))
        # Only a container check. CPP validates tensor names and quantization.
        return (magic == b'GGUF' and version in (2, 3) and tensors > 0
                and 24 + tensors * 24 + fields * 12 < path.stat().st_size)
    from safetensors import safe_open
    from safetensors import SafetensorError
    try:
        opened = safe_open(str(path), framework='np')
    except SafetensorError:
        return False
    with opened as weights:
        keys = weights.keys()
        if slot == 0 and backend == KREA_TURBO:
            return (any(k.endswith(('blocks.0.attn.wq.weight', 'blocks.0.attn.wq.weight_scale')) for k in keys)
                    and any(k.endswith(('blocks.0.attn.gate.weight', 'blocks.0.attn.gate.weight_scale')) for k in keys))
        if slot == 0 and backend == FLUX3_KLEIN:
            return (any(k.endswith('emb_in.image.weight') for k in keys)
                    and any(k.endswith('txt_in.weight') for k in keys))
        for key in keys:
            if slot == 0 and backend == FLUX_KLEIN:
                if key.endswith(('txt_in.weight', 'context_embedder.weight')):
                    return list(weights.get_slice(key).get_shape()) == [3072, 7680]
                continue
            if slot == 0 and key.endswith(('cap_embedder.1.weight', 'caption_embedder.1.weight')):
                return weights.get_slice(key).get_shape()[-1] == 2560
            if slot == 1 and key.endswith('embed_tokens.weight'):
                return weights.get_slice(key).get_shape()[-1] == 2560
            if slot == 2 and backend == KREA_TURBO:
                if key.endswith('decoder.conv1.weight'):
                    shape = weights.get_slice(key).get_shape()
                    return len(shape) == 5 and shape[1] == 16
                continue
            if slot == 2 and key.endswith('decoder.conv_in.weight'):
                return weights.get_slice(key).get_shape()[1] == (32 if backend in FLUX_BACKENDS else 16)
    return False


def resolve_file(roots, name, slot, backend):
    label, folder, _, example = _SLOTS[backend][slot]
    if (not isinstance(name, str) or not name or Path(name).anchor or '..' in Path(name).parts
            or ':' in name or '\0' in name):
        raise BackendError(f'Select {label} from models/{folder} (e.g. {example}). Refresh All Files after copying.')
    invalid = False
    for configured in roots:
        try:
            root = Path(configured).resolve()
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                continue
            if path.is_file():
                if path.suffix.lower() == Path(name).suffix.lower() and _compatible_path(path, slot, backend):
                    return path
                invalid = True
        except (OSError, ValueError, RuntimeError, struct.error, IndexError):
            invalid = True
    if invalid:
        raise BackendError(f'Incompatible or incomplete {label} file. Try {example}.')
    raise BackendError(f'Missing {label} in models/{folder}. Refresh All Files.')


def resolve(config, selection, backend=Z_IMAGE):
    return tuple(resolve_file(roots, name, slot, backend)
                 for slot, (roots, name) in enumerate(zip(model_folders(config), selection, strict=True)))


BASE_PREFIX = {backend: backend.removesuffix(' (CPP)') + ' | ' for backend in SPLIT_BACKENDS}
LORA_FOLDERS = {FLUX_KLEIN: 'FLUX.2', FLUX3_KLEIN: 'FLUX.3', Z_IMAGE: 'Z-Image', KREA_TURBO: 'Krea 2 Turbo'}
HEADING = '\u2500\u2500 '


def prepare_model_folders(config):
    split_families = tuple(LORA_FOLDERS.values())
    checkpoint_families = ('SDXL', 'SD15')
    for roots, families in (
        (config.paths_checkpoints, checkpoint_families),
        (config.paths_diffusion_models, split_families),
        (config.paths_loras, checkpoint_families + split_families),
    ):
        for family in families:
            folder = Path(roots[0]) / family
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                print(f'[Models] Could not create {folder}: {exc}')


def base_selection(value):
    if isinstance(value, str):
        for backend, prefix in BASE_PREFIX.items():
            if value.startswith(prefix):
                return backend, value[len(prefix):]
    return None, value


def lora_choices(filenames, backend):
    family = LORA_FOLDERS[backend].casefold()
    # Most entries in a shared library belong to another family. Parse paths
    # only for potential matches, including names with a leading './'.
    prefixes = (family + '/', family + '\\', '.')
    choices = []
    for name in filenames:
        if not os.fspath(name).casefold().startswith(prefixes):
            continue
        path = Path(name)
        if len(path.parts) > 1 and path.parts[0].casefold() == family and path.suffix.lower() == '.safetensors':
            choices.append(name)
    return choices


def configure(job, selection, loras=()):
    """Set effective values on this queued task only. Leave UI defaults intact."""
    from modules.flags import Performance
    from modules.guidance import GUIDANCE_STANDARD

    steps, scheduler = SPLIT_BACKENDS[job.renderer]
    job.split_files = selection
    job.base_model_name, _, job.vae_name = selection
    job.refiner_model_name = 'None'
    job.loras = list(loras)
    job.performance_loras, job.style_selections = [], []
    job.negative_prompt = ''
    job.performance_selection = Performance.SPEED
    job.steps = job.original_steps = steps
    job.overwrite_switch = -1
    job.cfg_scale, job.clip_skip = 1., 1
    job.sampler_name, job.scheduler_name = 'euler', scheduler
    job.guidance_mode = GUIDANCE_STANDARD
    job.freeu_enabled = job.cpp_ucache = False
    job.deep_cache_profile = job.tomesd_profile = 'off'


def find_vision(config):
    from modules.sd_cpp_downloads import KREA_VISION, verified
    for folder in config.paths_text_encoders:
        root = Path(folder).resolve()
        for name in VISION_FILES:
            for candidate in root.rglob(name):
                path = candidate.resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    continue
                try:
                    if name == KREA_VISION.filename and not verified(path, KREA_VISION):
                        continue
                    if _check_header(path, 1, KREA_TURBO):
                        return path
                except (OSError, struct.error):
                    continue
    return None


def reference_vision(config, encoder):
    if encoder.suffix.lower() in ('.safetensors', '.sft'):
        from safetensors import safe_open
        with safe_open(str(encoder), framework='np') as weights:
            if any(k.endswith('visual.patch_embed.proj.weight') for k in weights.keys()):
                return None
    projector = find_vision(config)
    if projector is None:
        raise BackendError('Krea references need a Qwen3-VL vision projector. Open Advanced > Model Downloads.')
    return projector


def references(job):
    """Use native Klein references, without invoking the SDXL IP-Adapter."""
    from modules import flags
    import numpy as np
    from PIL import Image

    if not job.input_image_checkbox or job.current_tab != 'ip':
        return ()
    if job.renderer == Z_IMAGE:
        tasks = getattr(job, 'cn_tasks', {})
        if any(tasks.get(kind) for kind in (flags.cn_ip, flags.cn_ip_face)):
            raise BackendError('Use PyraCanny or a prepared Control Map for Z-Image Turbo.')
        return ()
    if job.renderer not in REFERENCE_BACKENDS:
        raise BackendError('Choose a reference-capable CPP model.')
    rows = job.cn_tasks.get(flags.cn_ip, ())
    if (not rows or len(rows) > 4
            or any(items for kind, items in job.cn_tasks.items() if kind != flags.cn_ip)):
        raise BackendError('Use Input Image > Image Prompt with 1 to 4 ImagePrompt references for this model.')
    images = []
    for pixels, stop, weight in rows:
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3
                or pixels.shape[2] not in (3, 4) or min(pixels.shape[:2]) < 16):
            raise BackendError('Use an RGB reference image at least 16 pixels across.')
        if (stop, weight) != flags.default_parameters[flags.cn_ip]:
            job.warn('This model uses native references and ignores IP-Adapter Stop At and Weight.')
        image = Image.fromarray(pixels).convert('RGB')
        scale = min(1., (1048576 / (image.width * image.height)) ** .5)
        dimensions = tuple(max(16, 16 * round(d * scale / 16)) for d in image.size)
        if max(dimensions) > 4096:
            raise BackendError('Use a less extreme aspect ratio for the reference image.')
        if image.size != dimensions:
            image = image.resize(dimensions, Image.Resampling.BILINEAR)
        images.append(np.asarray(image))
    return tuple(images)
