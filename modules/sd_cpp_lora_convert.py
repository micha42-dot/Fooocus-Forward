"""Convert fal.ai trainer LoRAs (Krea 2, FLUX 2, ...) to native sd.cpp keys.

The fal trainers save PEFT wrappers whose keys start with
``base_model.model.``. The pinned engine matches LoRA tensors against the
native ``diffusion_model.*`` model names (or converts Kohya ``lora_unet_*``
keys itself), so an unmodified trainer file maps to zero tensors and sd-cli
exits with ``LoRA has no diffusion or text-encoder targets``.

The rewrite only touches the safetensors header; tensor bytes are copied
untouched, so every dtype including bfloat16 survives without torch. The UI
section under **Advanced** and ``tools/convert_fal_lora.py`` share this code.
"""
import json
import struct
from pathlib import Path

FAL_PREFIX = 'base_model.model.'
CPP_PREFIX = 'diffusion_model.'
SDCPP_SUFFIX = ' (sd-cpp)'


def convert(source: Path, target: Path) -> dict:
    """Rename the fal-PEFT prefix in place and return a mapping report."""
    raw = Path(source).read_bytes()
    (length,) = struct.unpack('<Q', raw[:8])
    header = json.loads(raw[8:8 + length].decode('utf-8'))
    body = memoryview(raw)[8 + length:]

    new_header = {}
    mapped, unmapped, layerwise = [], [], 0
    for key, info in header.items():
        if key == '__metadata__':
            new_header[key] = info
            continue
        new_key = CPP_PREFIX + key[len(FAL_PREFIX):] if key.startswith(FAL_PREFIX) else key
        if new_key in new_header:
            raise ValueError(f'Ziel-Schluessel existiert bereits: {new_key}')
        new_header[new_key] = info
        if key.startswith(FAL_PREFIX):
            mapped.append(key)
            if 'layerwise_blocks' in new_key:
                layerwise += 1
        else:
            unmapped.append(key)

    encoded = json.dumps(new_header, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    with open(target, 'wb') as out:
        out.write(struct.pack('<Q', len(encoded)))
        out.write(encoded)
        out.write(body)
    return {'mapped': len(mapped), 'layerwise': layerwise, 'unmapped': unmapped}


def split_lora_files(config) -> list:
    """Relative names ('<family>/<file>') across every split LoRA folder."""
    from modules.sd_cpp_split import LORA_FOLDERS
    names = []
    for folder in config.paths_loras:
        root = Path(folder)
        for family in LORA_FOLDERS.values():
            if (root / family).is_dir():
                names.extend(f'{family}/{path.name}' for path in sorted((root / family).glob('*.safetensors')))
    return sorted(set(names))


def resolve(config, name: str) -> Path:
    """Find a relative LoRA name in the configured lora folders."""
    for folder in config.paths_loras:
        path = Path(folder) / name
        if path.is_file():
            return path
    raise FileNotFoundError(f'LoRA nicht gefunden: {name}')
