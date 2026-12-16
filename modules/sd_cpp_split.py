"""Local split weights for the pinned stable-diffusion.cpp Z-Image Turbo and FLUX.2 Klein 4B recipes."""
from pathlib import Path
import re
import struct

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


def _matches(name, slot, backend):
    path = Path(name)
    suffixes = ('.safetensors', '.sft') if slot == 2 else ('.safetensors', '.gguf')
    stem = re.sub(r'[^a-z0-9]', '', path.stem.lower())
    return (path.suffix.lower() in suffixes and re.fullmatch(_SLOTS[backend][slot][2], stem)
            and not any(word in stem for word in ('lora', 'control', 'patch', 'mmproj')))


def model_folders(config):
    return (config.paths_diffusion_models, config.paths_text_encoders,
            getattr(config, 'paths_z_image_vae', [config.path_vae]))


def _compatible_path(path, slot, backend, signature=None):
    from modules.sd_cpp_downloads import catalog_match
    match = catalog_match(path, slot, backend, signature)
    if match is not None:
        return match
    return bool(_matches(path.name, slot, backend) and _check_header(path, slot, backend))


def scan(config, backends=SPLIT_BACKENDS):
    """One snapshot per refresh. Keep the first valid copy across search roots."""
    from modules.sd_cpp_downloads import file_signature
    index = {backend: [{}, {}, {}] for backend in backends}
    for slot, roots in enumerate(model_folders(config)):
        for root in dict.fromkeys(Path(folder).resolve() for folder in roots):
            for path in root.rglob('*'):
                if path.suffix.lower() not in ('.gguf', '.safetensors', '.sft'):
                    continue
                try:
                    resolved = path.resolve()
                    if (not resolved.is_relative_to(root) or not resolved.is_file()
                            or resolved.suffix.lower() != path.suffix.lower()):
                        continue
                    name = str(path.relative_to(root))
                    signature = file_signature(resolved)
                    for backend, rows in index.items():
                        if name not in rows[slot] and _compatible_path(resolved, slot, backend, signature):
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
        for key in weights.keys():
            if slot == 0 and backend == KREA_TURBO:
                keys = weights.keys()
                return (any(k.endswith(('blocks.0.attn.wq.weight', 'blocks.0.attn.wq.weight_scale')) for k in keys)
                        and any(k.endswith(('blocks.0.attn.gate.weight', 'blocks.0.attn.gate.weight_scale')) for k in keys))
            if slot == 0 and backend == FLUX3_KLEIN:
                keys = weights.keys()
                return (any(k.endswith('emb_in.image.weight') for k in keys)
                        and any(k.endswith('txt_in.weight') for k in keys))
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
    return [name for name in filenames if Path(name).parts[0].casefold() == LORA_FOLDERS[backend].casefold()
            and Path(name).suffix.lower() == '.safetensors' and len(Path(name).parts) > 1]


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
    for folder in config.paths_text_encoders:
        root = Path(folder).resolve()
        for name in VISION_FILES:
            for candidate in root.rglob(name):
                path = candidate.resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    continue
                try:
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
    if job.renderer not in REFERENCE_BACKENDS:
        raise BackendError('Use Upscale or Variation, or Inpaint or Outpaint with Z-Image Turbo.')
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
