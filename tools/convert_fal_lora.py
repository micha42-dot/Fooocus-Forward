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


def main() -> int:
    parser = argparse.ArgumentParser(description='Konvertiert fal-ai-Trainer-LoRAs (Krea 2, FLUX 2, ...) fuer sd.cpp.')
    parser.add_argument('source', type=Path, help='Die .safetensors-Datei aus dem fal-Trainer.')
    parser.add_argument('-o', '--output', type=Path,
                         help='Zieldatei (Standard: "<Name> (sd-cpp).safetensors" daneben).')
    args = parser.parse_args()

    if not args.source.is_file():
        print(f'Datei nicht gefunden: {args.source}')
        return 1
    target = args.output or args.source.with_name(args.source.stem + SDCPP_SUFFIX + args.source.suffix)
    try:
        report = convert(args.source, target)
    except (OSError, ValueError, ImportError) as error:
        print(f'Konvertierung fehlgeschlagen: {error}')
        return 1
    print(f'Schluessel umbenannt ({FAL_PREFIX} -> {CPP_PREFIX}): {report["mapped"]}')
    print(f'  davon Textfusions-Blöcke (layerwise_blocks): {report["layerwise"]}')
    if report['unmapped']:
        preview = ', '.join(report['unmapped'][:5])
        print(f'  Ohne fal-Präfix unverändert gelassen: {len(report["unmapped"])} ({preview}'
              + (' ...' if len(report['unmapped']) > 5 else '') + ')')
    if not report['mapped']:
        print('Hinweis: Keine fal-PEFT-Schluessel gefunden. Die Datei nutzt vermutlich ein anderes Format.')
        return 1
    print(f'Geschrieben: {target}')
    print('In Fooocus die konvertierte Datei im passenden Split-Backend auswählen '
          '(oder Advanced → fal.ai LoRA Converter benutzen).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
