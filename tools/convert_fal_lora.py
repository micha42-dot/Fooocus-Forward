"""Command-line wrapper around modules.sd_cpp_lora_convert.

Converts fal.ai trainer LoRAs (Krea 2, FLUX 2, ...) for the local sd.cpp run.
Run from the Fooocus root or by absolute path:

    python tools/convert_fal_lora.py "models/loras/FLUX.2/Mein LoRA.safetensors"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.sd_cpp_lora_convert import CPP_PREFIX, FAL_PREFIX, SDCPP_SUFFIX, convert


def emit(message):
    """Print paths and diagnostics even on a strict legacy Windows console."""
    encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    try:
        text = str(message).encode(encoding, errors='backslashreplace').decode(encoding, errors='replace')
    except (LookupError, UnicodeError):
        text = str(message).encode('utf-8', errors='backslashreplace').decode('utf-8')
    print(text)


def main() -> int:
    parser = argparse.ArgumentParser(description='Konvertiert fal-ai-Trainer-LoRAs (Krea 2, FLUX 2, ...) fuer sd.cpp.')
    parser.add_argument('source', type=Path, help='Die .safetensors-Datei aus dem fal-Trainer.')
    parser.add_argument('-o', '--output', type=Path,
                         help='Zieldatei (Standard: "<Name> (sd-cpp).safetensors" daneben).')
    args = parser.parse_args()

    if not args.source.is_file():
        emit(f'Datei nicht gefunden: {args.source}')
        return 1
    target = args.output or args.source.with_name(args.source.stem + SDCPP_SUFFIX + args.source.suffix)
    try:
        report = convert(args.source, target)
    except (OSError, ValueError, ImportError) as error:
        emit(f'Konvertierung fehlgeschlagen: {error}')
        return 1
    emit(f'Schluessel umbenannt ({FAL_PREFIX} -> {CPP_PREFIX}): {report["mapped"]}')
    emit(f'  davon Textfusions-Blöcke (layerwise_blocks): {report["layerwise"]}')
    if report['unmapped']:
        preview = ', '.join(report['unmapped'][:5])
        emit(f'  Ohne fal-Präfix unverändert gelassen: {len(report["unmapped"])} ({preview}'
              + (' ...' if len(report['unmapped']) > 5 else '') + ')')
    if not report['mapped']:
        emit('Hinweis: Keine fal-PEFT-Schluessel gefunden. Die Datei nutzt vermutlich ein anderes Format.')
        return 1
    emit(f'Geschrieben: {target}')
    emit('In Fooocus die konvertierte Datei im passenden Split-Backend auswählen '
          '(oder Advanced → fal.ai LoRA Converter benutzen).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
