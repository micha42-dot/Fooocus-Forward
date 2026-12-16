"""Local split weights for the pinned stable-diffusion.cpp Z-Image Turbo recipe."""
from pathlib import Path
import re
import struct

from modules.sd_cpp import BackendError

# Match the published leejet, unsloth and Comfy-Org filenames. Never offer an
# arbitrary SD checkpoint, the non-distilled Z-Image base or a control adapter.
_SLOTS = (
    ('Z-Image Turbo', 'diffusion_models', r'zimageturbo.*', 'z_image_turbo-Q4_K.gguf'),
    ('Qwen3 4B', 'text_encoders', r'qwen34b.*', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'),
    ('FLUX VAE', 'vae', r'(ae|flux1?ae|flux1?vae).*', 'ae.safetensors'),
)


def _matches(name, slot):
    path = Path(name)
    suffixes = ('.safetensors', '.sft') if slot == 2 else ('.safetensors', '.gguf')
    stem = re.sub(r'[^a-z0-9]', '', path.stem.lower())
    return (path.suffix.lower() in suffixes and re.fullmatch(_SLOTS[slot][2], stem)
            and not any(word in stem for word in ('lora', 'control', 'patch', 'mmproj')))


def _folders(config):
    return (config.paths_diffusion_models, config.paths_text_encoders,
            getattr(config, 'paths_z_image_vae', [config.path_vae]))


def choices(config):
    rows = []
    for slot, roots in enumerate(_folders(config)):
        names = set()
        for folder in roots:
            root = Path(folder).resolve()
            for path in root.rglob('*'):
                if (_matches(path.name, slot) and path.is_file()
                        and path.resolve().is_relative_to(root)):
                    names.add(str(path.relative_to(root)))
        preferred = _SLOTS[slot][3].lower()
        rows.append(sorted(names, key=lambda n: (Path(n).name.lower() != preferred, n.lower())))
    return rows


def _check_header(path, slot):
    if path.suffix.lower() == '.gguf':
        with path.open('rb') as f:
            magic, version, tensors, fields = struct.unpack('<4sIQQ', f.read(24))
        # Only a container check. CPP validates tensor names and quantization.
        return (magic == b'GGUF' and version in (2, 3) and tensors > 0
                and 24 + tensors * 24 + fields * 12 < path.stat().st_size)
    from safetensors import safe_open
    with safe_open(str(path), framework='np') as weights:
        for key in weights.keys():
            if slot == 0 and key.endswith(('cap_embedder.1.weight', 'caption_embedder.1.weight')):
                return weights.get_slice(key).get_shape()[-1] == 2560
            if slot == 1 and key.endswith('embed_tokens.weight'):
                return weights.get_slice(key).get_shape()[-1] == 2560
            if slot == 2 and key.endswith('decoder.conv_in.weight'):
                return weights.get_slice(key).get_shape()[1] == 16
    return False


def resolve(config, selection):
    paths = []
    for slot, roots in enumerate(_folders(config)):
        label, folder, _, example = _SLOTS[slot]
        name = selection[slot]
        if (not isinstance(name, str) or not name or Path(name).anchor or '..' in Path(name).parts
                or ':' in name or '\0' in name or not _matches(name, slot)):
            raise BackendError(f'Select {label} from models/{folder} (e.g. {example}). Refresh All Files after copying.')
        try:
            for configured in roots:
                root = Path(configured).resolve()
                path = (root / name).resolve()
                if not path.is_relative_to(root):
                    raise BackendError(f'{label} must stay inside its configured folder.')
                if path.is_file():
                    if path.suffix.lower() != Path(name).suffix.lower() or not _check_header(path, slot):
                        raise BackendError(f'Incompatible {label} file. Try {example}.')
                    paths.append(path)
                    break
            else:
                raise BackendError(f'Missing {label} in models/{folder}. Refresh All Files.')
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f'Cannot read {label}. Check that the download is complete.') from exc
    return tuple(paths)


def configure(job, selection):
    """Set effective values on this queued task only. Leave UI defaults intact."""
    from modules.flags import Performance
    from modules.guidance import GUIDANCE_STANDARD

    job.z_image_files = selection
    job.base_model_name, _, job.vae_name = selection
    job.refiner_model_name = 'None'
    job.loras, job.performance_loras, job.style_selections = [], [], []
    job.negative_prompt = ''
    job.performance_selection = Performance.SPEED
    job.steps = job.original_steps = 8
    job.overwrite_step = job.overwrite_switch = -1
    job.cfg_scale, job.clip_skip = 1., 1
    job.sampler_name, job.scheduler_name = 'euler', 'normal'
    job.guidance_mode = GUIDANCE_STANDARD
    job.freeu_enabled = job.cpp_ucache = False
    job.deep_cache_profile = job.tomesd_profile = 'off'
