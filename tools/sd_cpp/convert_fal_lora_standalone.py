"""Portable twin of modules/sd_cpp_lora_convert.py for the drop-in .bat pair.

Keep this file in sync with the module: the tests convert the same fixture
with both and compare the output bytes. Together with Konvertiere-fal-LoRA.bat
it can live in any LoRA folder; drag a fal.ai trainer LoRA onto the .bat or
run it directly:

    python convert_fal_lora_standalone.py "<lora>.safetensors"
"""
import json
import struct
import sys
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


def main(argv) -> int:
    if len(argv) != 2:
        print('Aufruf: python convert_fal_lora_standalone.py "<lora>.safetensors"')
        return 2
    source = Path(argv[1])
    if not source.is_file():
        print(f'Datei nicht gefunden: {source}')
        return 1
    target = source.with_name(source.stem + SDCPP_SUFFIX + source.suffix)
    try:
        report = convert(source, target)
    except (OSError, ValueError) as error:
        print(f'Konvertierung fehlgeschlagen: {error}')
        return 1
    print(f'Schluessel umbenannt ({FAL_PREFIX} -> {CPP_PREFIX}): {report["mapped"]}')
    print(f'  davon Textfusions-Bloecke (layerwise_blocks): {report["layerwise"]}')
    if report['unmapped']:
        preview = ', '.join(report['unmapped'][:5])
        print(f'  Ohne fal-Praefix unveraendert gelassen: {len(report["unmapped"])} ({preview}'
              + (' ...' if len(report['unmapped']) > 5 else '') + ')')
    print(f'Geschrieben: {target}')
    if not report['mapped']:
        print('Keine fal-PEFT-Schluessel gefunden. Die Datei nutzt vermutlich ein anderes Format.')
        return 1
    print('Die (sd-cpp)-Datei anschliessend in Fooocus auswaehlen.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
