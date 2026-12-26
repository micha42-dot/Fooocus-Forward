"""Assign local LoRAs to the compatible CPP model using only safetensors headers."""
from functools import lru_cache
from pathlib import Path
import re

from modules.model_signature import file_signature
from modules.sd_cpp import BackendError


SD1 = 'SD 1.5'
XL = 'SDXL'


def family(weights):
    # The input axis of a K/V projection in *cross* attention is the text
    # context width. A CLIP-L width of 768 alone also occurs in SDXL.
    widths = set()
    xl_text = False
    for key in weights.keys():
        k = key.lower().replace('.', '_')
        if k.startswith(('lora_te2_', 'text_encoder_2_', 'lora_te1_')):
            xl_text = True
        if not re.search(r'attn2_to_[kv]_(?:lora_down|lora_a(?:_default)?|lora_linear_layer_down)_weight$', k):
            continue
        shape = weights.get_slice(key).get_shape()
        if len(shape) >= 2:
            widths.add(shape[1])
    if widths:
        if widths == {768} and not xl_text:
            return SD1
        if widths == {2048}:
            return XL
        return 'incompatible'
    if xl_text:
        return XL
    info = weights.metadata() or {}
    for key in ('modelspec.architecture', 'ss_base_model_version'):
        value = (info.get(key) or '').lower()
        if 'refiner' in value:
            return 'incompatible'
        if re.match(r'(?:sdxl|stable-diffusion-xl)[-_ /.]?(?:v?1|base|$)', value):
            return XL
        if re.match(r'(?:sd[_-]?v?1[45]?|stable-diffusion-v1)(?:[._ /-]|$)', value):
            return SD1
        if value.startswith(('sd_v2', 'stable-diffusion-v2', 'sdxl_refiner', 'flux', 'sd3')):
            return 'incompatible'
    if (info.get('ss_v2') or '').lower() == 'true':
        return 'incompatible'
    return None


@lru_cache(maxsize=256)
def inspect_lora(path, signature):
    """Validate once and reuse the classification when routing to a refiner."""
    from safetensors import safe_open
    with safe_open(str(path), framework='np') as weights:
        if not any(marker in key.lower() for key in weights.keys() for marker in ('lora', 'lokr', 'hada_')):
            raise BackendError(f'Expected a LoRA adapter: {path.name}.')
        return family(weights)


def route(selected, resolved, sd1, refiner, warn):
    """Preserve signed weights, relative UI names and order for both stages."""
    base = SD1 if sd1 else XL
    target = (SD1 if refiner.sd1 else XL) if refiner else None
    used, first, second = [], [], []
    for entry, adapter in zip(selected, resolved, strict=True):
        name, _ = entry
        path, weight = adapter
        try:
            kind = inspect_lora(path, file_signature(path))
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f'Cannot inspect LoRA header: {name}') from exc
        if kind is None:
            # Optional hints for old adapters with no architecture metadata.
            parts = Path(str(name).replace('\\', '/')).parts[:-1]
            for part in reversed(parts):
                key = re.sub(r'[ ._-]', '', part.lower())
                if key in ('sd15', 'sd1', 'sdxl'):
                    kind = XL if key == 'sdxl' else SD1
                    break
        if kind is None:
            kind = base
            if target and target != base:
                warn(f'Unknown LoRA family for {name}. Using {base}. For SD 1.5 place it under loras/SD15/.')
        stages = []
        if kind == base:
            first.append(adapter)
            stages.append('base ' + base)
        if kind == target:
            second.append(adapter)
            stages.append('refiner ' + target)
        if not stages:
            warn(f'Skipped LoRA {name} ({kind}). Select a compatible base or refiner.')
            continue
        used.append(entry)
        print(f'[CPP LoRA] {name} ({weight:g}) -> {", ".join(stages)}', flush=True)
    return used, tuple(first), tuple(second)
