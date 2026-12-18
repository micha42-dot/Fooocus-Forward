"""Portable .ckpt (PyTorch pickle) to .safetensors converter for stable-diffusion.cpp.

Drop-in twin for Konvertiere-ckpt.bat: both files live beside the checkpoints
(models/checkpoints). The engine reads only .safetensors; the classic Civitai
.ckpt pickle needs a one-time conversion. Requires a Python with torch — the
Fooocus python_embeded qualifies.

    python convert_ckpt_standalone.py "mein-modell.ckpt"

The picker loads with weights_only=True, so a pickle cannot execute code. If
that rejects an exotic file, the message says so instead of silently loading
unsafely.
"""
import sys
from pathlib import Path

PICKLE_SUFFIXES = ('.ckpt', '.pt', '.pth', '.bin')


def prepare(data):
    """Unwrap a state_dict and keep only clonable tensors (duck-typed for tests)."""
    if isinstance(data, dict):
        inner = data.get('state_dict')
        if isinstance(inner, dict):
            data = inner
    cleaned = {}
    if not isinstance(data, dict):
        return cleaned
    for key, value in data.items():
        if hasattr(value, 'detach'):
            value = value.detach()
        if hasattr(value, 'clone') and hasattr(value, 'contiguous'):
            cleaned[str(key)] = value.clone().contiguous()
    return cleaned


def main(argv) -> int:
    if len(argv) != 2:
        print('Aufruf: python convert_ckpt_standalone.py "mein-modell.ckpt"')
        return 2
    source = Path(argv[1])
    if source.suffix.lower() == '.safetensors':
        print('Diese Datei ist bereits .safetensors - nichts zu konvertieren.')
        return 0
    if source.suffix.lower() not in PICKLE_SUFFIXES:
        print(f"'{source.name}' ist kein .ckpt/.pt/.pth/.bin-Pickle.")
        return 2
    if not source.is_file():
        print(f'Datei nicht gefunden: {source}')
        return 1
    try:
        import torch
    except ImportError:
        print('Dieses Python hat kein torch. Das python_embeded von Fooocus verwenden.')
        return 1
    print(f'Lade {source.name} ({source.stat().st_size / (1024 * 1024):.0f} MiB) ...')
    try:
        data = torch.load(str(source), map_location='cpu', weights_only=True)
    except Exception as error:
        print(f'Lesen fehlgeschlagen: {error}')
        print('Hinweis: Der sichere Lader (weights_only=True) akzeptiert nur reine')
        print('Tensordaten und keine komplexen Pickle-Objekte. Wenn die Datei von einer')
        print('vertrauenswuerdigen Quelle stammt und alt ist, kann ein manuelles')
        print('torch.load(..., weights_only=False) helfen - bewusst und mit Risiko.')
        return 1
    cleaned = prepare(data)
    if not cleaned:
        print('Keine Tensoren im Pickle gefunden - kein Standard-Checkpoint-Format?')
        return 1
    from safetensors.torch import save_file
    target = source.with_suffix('.safetensors')
    print(f'Schreibe {target.name} ({len(cleaned)} Tensoren) ...')
    save_file(cleaned, str(target))
    print(f'Geschrieben: {target}')
    print('Danach in Fooocus: Refresh All Files und die .safetensors-Datei auswaehlen.')
    print('Hinweis: Das Modell muss den CLIP-Text-Encoder und die VAE eingebettet')
    print('haben, sonst lehnt der CPP-Backend die Datei ab.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
