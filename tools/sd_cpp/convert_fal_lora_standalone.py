"""Portable fal.ai LoRA conversion shared by Forward and the standalone launcher."""
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

FAL_PREFIX = 'base_model.model.'
CPP_PREFIX = 'diffusion_model.'
SDCPP_SUFFIX = ' (sd-cpp)'


def emit(message):
    """Keep standalone diagnostics usable on strict cp1252 consoles."""
    encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    try:
        text = str(message).encode(encoding, errors='backslashreplace').decode(encoding, errors='replace')
    except (LookupError, UnicodeError):
        text = str(message).encode('utf-8', errors='backslashreplace').decode('utf-8')
    print(text)


def convert(source: Path, target: Path) -> dict:
    """Rewrite only the header, then publish the complete file without replacing anything."""
    from safetensors import SafetensorError, safe_open

    source, target = Path(source), Path(target)
    if source.suffix.lower() != '.safetensors' or target.suffix.lower() != '.safetensors':
        raise ValueError('Choose a .safetensors file.')
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Output already exists: {target.name}')
    try:
        with safe_open(str(source), framework='np') as weights:
            keys = set(weights.keys())
    except (SafetensorError, OverflowError) as exc:
        raise ValueError('Invalid or incomplete safetensors file.') from exc

    with source.open('rb') as src:
        prefix = src.read(8)
        length = int.from_bytes(prefix, 'little')
        if len(prefix) != 8 or not 0 < length <= 100_000_000:
            raise ValueError('Invalid safetensors header.')
        header = json.loads(src.read(length).decode('utf-8'))
        if not isinstance(header, dict) or set(header) - {'__metadata__'} != keys:
            raise ValueError('Inconsistent safetensors header.')
        rewritten = {}
        mapped, layerwise, unmapped = 0, 0, []
        for key, info in header.items():
            name = key
            if key.startswith(FAL_PREFIX):
                name = CPP_PREFIX + key[len(FAL_PREFIX):]
                mapped += 1
                layerwise += int('layerwise_blocks' in name)
            elif key != '__metadata__':
                unmapped.append(key)
            if name in rewritten:
                raise ValueError(f'Duplicate tensor key: {name}')
            rewritten[name] = info
        report = dict(mapped=mapped, layerwise=layerwise, unmapped=unmapped)
        if not mapped:
            return report
        encoded = json.dumps(rewritten, separators=(',', ':'), ensure_ascii=False).encode()
        encoded += b' ' * (-len(encoded) % 8)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / 'converted.tmp'
            with staged.open('xb') as out:
                out.write(struct.pack('<Q', len(encoded)))
                out.write(encoded)
                shutil.copyfileobj(src, out, length=1024 * 1024)
            try:
                with safe_open(str(staged), framework='np'):
                    pass
            except SafetensorError as exc:
                raise ValueError('Could not verify the converted file.') from exc
            if os.name == 'nt':
                os.rename(staged, target)
            else:
                os.link(staged, target)
        return report


def main(argv) -> int:
    if len(argv) != 2:
        emit('Aufruf: python convert_fal_lora_standalone.py "<lora>.safetensors"')
        return 2
    source = Path(argv[1])
    if not source.is_file():
        emit(f'Datei nicht gefunden: {source}')
        return 1
    target = source.with_name(source.stem + SDCPP_SUFFIX + source.suffix)
    try:
        report = convert(source, target)
    except (OSError, ValueError, ImportError) as error:
        emit(f'Konvertierung fehlgeschlagen: {error}')
        return 1
    emit(f'Schluessel umbenannt ({FAL_PREFIX} -> {CPP_PREFIX}): {report["mapped"]}')
    emit(f'  davon Textfusions-Bloecke (layerwise_blocks): {report["layerwise"]}')
    if report['unmapped']:
        preview = ', '.join(report['unmapped'][:5])
        emit(f'  Ohne fal-Praefix unveraendert gelassen: {len(report["unmapped"])} ({preview}'
              + (' ...' if len(report['unmapped']) > 5 else '') + ')')
    if not report['mapped']:
        emit('Keine fal-PEFT-Schluessel gefunden. Die Datei nutzt vermutlich ein anderes Format.')
        return 1
    emit(f'Geschrieben: {target}')
    emit('Die (sd-cpp)-Datei anschliessend in Fooocus auswaehlen.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
