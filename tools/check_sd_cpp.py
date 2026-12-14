"""Probe a local sd-cli build, optionally sampling one SDXL image. No downloads."""

import argparse
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli', type=Path, help='Path to sd-cli or sd-cli.exe.')
    parser.add_argument('--model', type=Path, help='Optional full SDXL .safetensors checkpoint.')
    parser.add_argument('--out', type=Path, help='New PNG file for the optional test image.')
    args = parser.parse_args()
    if bool(args.model) != bool(args.out):
        parser.error('Supply --model and --out together.')
    cli = args.cli.resolve(strict=True)
    if sys.platform == 'win32' and cli.suffix.lower() != '.exe':
        parser.error('Select the sd-cli.exe executable.')

    def query(flag):
        return subprocess.run([str(cli), flag], check=True, capture_output=True, timeout=90,
                              text=True, encoding='utf-8', errors='replace')

    version = query('--version')
    print((version.stdout or version.stderr).strip())
    devices = query('--list-devices')
    print(devices.stdout.strip())
    help_text = query('--help')
    for flag in ('--model', '--prompt-file', '--negative-prompt-file', '--sampling-method',
                 '--scheduler', '--clip-skip', '--seed', '--output', '--init-img', '--mask',
                 '--strength', '--vae', '--vae-tiling', '--lora-model-dir'):
        if flag not in help_text.stdout + help_text.stderr:
            parser.error(f'This build does not advertise {flag}.')
    if not args.model:
        print('CLI probe passed. No model loaded or image generated.')
        return

    if args.out.exists() or args.out.suffix.lower() != '.png':
        parser.error('Choose a new PNG output path.')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from modules import sd_cpp
    from PIL import Image

    try:
        model = sd_cpp.sdxl_checkpoint(args.model.name, [args.model.parent])
        request = sd_cpp.RenderRequest(model, 'a red bicycle by a stone wall, daylight', 'blurry',
                                       1024, 1024, 42, 30, 5., 'euler', 'karras', 2)
        start = time.perf_counter()
        pixels = sd_cpp.render(cli, request, lambda: False, lambda n: print(f'Step {n}/{request.steps}'))
        elapsed = time.perf_counter() - start
        with args.out.open('xb') as output:
            Image.fromarray(pixels).save(output, format='PNG')
        print(f'{args.out} ({elapsed:.2f} seconds including startup and loading)')
    except sd_cpp.BackendError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
