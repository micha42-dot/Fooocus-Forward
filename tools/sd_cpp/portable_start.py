"""Portable CPP launcher. Each package installs its own test_<backend>.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

test = Path(__file__).resolve().parent
app = test / 'Fooocus'
parser = argparse.ArgumentParser(description=__doc__)
devices = ('cuda', 'vulkan', 'cpu')
parser.add_argument('mode', nargs='?', default='cuda', choices=(*devices, 'check'))
parser.add_argument('--check', action='store_true', help='Check the selected device without starting Fooocus.')
parser.add_argument('--no-mmap', action='store_true', help='Use normal read operations for CUDA benchmarking.')
parser.add_argument('--conv-off', action='store_true', help='Test CUDA SDXL without direct UNet convolution.')
options = parser.parse_args()
mode = options.mode
if options.conv_off and (mode != 'cuda' or os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1'):
    parser.error('Use Start-CPP.bat --conv-off with the standard CUDA launcher.')
if not (app / 'launch.py').is_file():
    raise SystemExit('Fooocus/launch.py fehlt. Das CPP-Paket neben run.bat entpacken.')
if mode == 'check':
    installed = [device for device in devices if (test / device / 'sd-cli.exe').is_file()]
    if not installed:
        raise SystemExit('Kein CPP-Paket gefunden. Standard ist CUDA.')
    codes = [subprocess.call([sys.executable, '-B', '-s', str(Path(__file__).resolve()), device, '--check'])
             for device in installed]
    raise SystemExit(int(any(codes)))
cli = test / mode / 'sd-cli.exe'
if not cli.is_file():
    raise SystemExit(f'Datei fehlt: {cli}. Das {mode.upper()}-Paket neben run.bat entpacken.')
os.chdir(app)
sys.path.insert(0, str(app))
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
config_name = 'Test-Konfiguration-CUDA' if mode == 'cuda' else 'Test-Konfiguration'
os.environ['config_path'] = str(test / (config_name + '.txt'))
os.environ['config_example_path'] = str(test / (config_name + '-Beispiel.txt'))
os.environ['path_outputs'] = str(app / 'outputs')
print('Ausgabeordner:', os.environ['path_outputs'])
os.environ.pop('path_checkpoints', None)


def prepare_cuda(cli):
    """sd-cli is a separate process. PyTorch's DLL search handles do not carry over."""
    import torch

    if not (cli.parent / 'ggml-cuda.dll').is_file():
        raise SystemExit('CUDA-Paket unvollstaendig. Den Ordner cuda neben Start-CPP.bat entpacken.')
    if not torch.cuda.is_available():
        raise SystemExit('PyTorch erkennt keine CUDA-GPU. NVIDIA-Treiber und Fooocus-Python pruefen.')
    print('[CUDA] PyTorch:', torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda, flush=True)
    torch_lib = Path(torch.__file__).resolve().parent / 'lib'
    runtime = ('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')
    if torch_lib.is_dir():
        # Process-local only. The executable's directory takes precedence on Windows.
        os.environ['PATH'] = str(torch_lib) + os.pathsep + os.environ.get('PATH', '')
    hint = ('Bei fehlenden oder inkompatiblen CUDA-12-DLLs: cudart-sd-bin-win-cu12-x64.zip '
            'aus dem sd.cpp-Release master-1243-999f489 direkt in den Ordner cuda entpacken.')
    for folder in (cli.parent, torch_lib):
        if all((folder / name).is_file() for name in runtime):
            print('[CUDA] Laufzeit gefunden:', folder, flush=True)
            break
    else:
        import shutil
        if not all(shutil.which(name) for name in runtime):
            raise SystemExit(hint)
    return hint


def check_device(cli, mode, hint):
    expected = {'cuda': 'CUDA0', 'vulkan': 'Vulkan0', 'cpu': 'CPU'}[mode]
    try:
        devices = subprocess.run([str(cli), '--list-devices'], cwd=cli.parent, capture_output=True,
                                 timeout=60, encoding='utf-8', errors='replace')
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f'{mode.upper()}-Geraetepruefung fehlgeschlagen: {exc}. {hint}') from exc
    matches = [line for line in devices.stdout.splitlines() if line.upper().split()[:1] == [expected.upper()]]
    if devices.returncode or not matches:
        print((devices.stderr + devices.stdout)[-1200:])
        raise SystemExit(f'sd-cli erkennt kein {expected} (Exit 0x{devices.returncode & 0xFFFFFFFF:08X}). {hint}')
    print(f'[{mode.upper()}] sd-cli:', matches[0], flush=True)


if mode == 'cuda' or options.check:
    check_device(cli, mode, prepare_cuda(cli) if mode == 'cuda' else 'Treiber und Paket pruefen.')
if options.check:
    raise SystemExit(0)

use_mmap = mode == 'cuda' and not options.no_mmap
os.environ['FOOOCUS_CPP_DEVICE'] = mode
os.environ['FOOOCUS_CPP_MMAP'] = '1' if use_mmap else '0'
os.environ['FOOOCUS_CPP_CONV_OFF'] = '1' if options.conv_off else '0'
label = 'cuda-mmap' if use_mmap else mode
if options.conv_off:
    label += '-conv-off'
    print('[sd-cli] CUDA test: direct convolution off for text-to-image UNet only.')
if mode == 'cuda' and os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1':
    label += '-batch'
    print('[sd-cli] Experimental SDXL batched CFG. Leave UCache and tiled VAE off for this test.')
print(f'[sd-cli] Standard: stable-diffusion.cpp ({mode.upper()}). Benchmark: {label}', flush=True)

# Reuse existing model folders without writing to the original Fooocus configuration.
custom = test / 'Modellordner.txt'
locations = []
roots = []
def add_location(path):
    if (path / 'checkpoints').is_dir():
        roots.append(path)
        path = path / 'checkpoints'
    if path.is_dir():
        locations.append(str(path.resolve()))
        if path.name.lower() == 'checkpoints':
            roots.append(path.parent)

def configured_folders(host, key):
    try:
        paths = json.loads((host / 'config.txt').read_text(encoding='utf-8-sig')).get(key, [])
    except (OSError, ValueError, AttributeError):
        return []
    return [host / value for value in (paths if isinstance(paths, list) else [paths])
            if isinstance(value, str) and value and (host / value).is_dir()]

hosts = (test.parent / 'Fooocus', app, test, test.parent)
lines = custom.read_text(encoding='utf-8-sig').splitlines() if custom.is_file() else []
paths = [line.strip().strip('"') for line in lines if line.strip()]
if paths:
    for value in paths:
        path = Path(value)
        if not path.is_absolute() or not path.is_dir():
            raise SystemExit(f'Ungueltiger Modellordner in Modellordner.txt: {value}')
        add_location(path)
else:
    for host in hosts:
        if (host / 'launch.py').is_file() or host == test.parent / 'Fooocus':
            for path in configured_folders(host, 'path_checkpoints'):
                add_location(path)
        add_location(host / 'models' / 'checkpoints')
        roots.append(host / 'models')
locations = list(dict.fromkeys(locations))
if not locations:
    raise SystemExit('Kein Modellordner gefunden. Den vollen Pfad zu models oder checkpoints in Modellordner.txt eintragen.')
print('Checkpoints:', locations)

# Fooocus creates default model directories for missing optional components.
# Give those components an empty test directory instead.
empty = test / 'Temp' / 'Leer'
empty.mkdir(parents=True, exist_ok=True)
lora_file = test / 'LoRA-Ordner.txt'
lines = lora_file.read_text(encoding='utf-8-sig').splitlines() if lora_file.is_file() else []
loras = [Path(line.strip().strip('"')) for line in lines if line.strip()]
if loras:
    for folder in loras:
        if not folder.is_absolute() or not folder.is_dir():
            raise SystemExit(f'Ungueltiger Pfad in LoRA-Ordner.txt: {folder}')
else:
    for host in hosts:
        if (host / 'launch.py').is_file() or host == test.parent / 'Fooocus':
            loras.extend(configured_folders(host, 'path_loras'))
    loras.extend(root / 'loras' for root in roots)
    loras.extend(host / 'models' / 'loras' for host in hosts)
loras = list(dict.fromkeys(folder.resolve() for folder in loras if folder.is_dir()))
print('LoRAs:', [str(folder) for folder in loras] or 'Kein Ordner gefunden. Pfad in LoRA-Ordner.txt eintragen.')
data = {'path_checkpoints': locations, 'path_loras': [str(path) for path in loras or [empty]]}

def has_expansion(folder):
    return ((folder / 'positive.txt').is_file() and (folder / 'config.json').is_file()
            and any((folder / f).is_file() for f in ('model.safetensors', 'pytorch_model.bin'))
            and ((folder / 'tokenizer.json').is_file()
                 or ((folder / 'vocab.json').is_file() and (folder / 'merges.txt').is_file())))


for name in ('embeddings', 'vae_approx', 'vae', 'upscale_models', 'inpaint',
             'controlnet', 'clip_vision', 'fooocus_expansion', 'safety_checker', 'sam'):
    subdir = 'prompt_expansion/fooocus_expansion' if name == 'fooocus_expansion' else name
    folders = [p for host in hosts for p in configured_folders(host, 'path_' + name)]
    folders.extend(root / subdir for root in roots if (root / subdir).is_dir())
    if name == 'inpaint':
        folders.sort(key=lambda p: not (p / 'fooocus_inpaint_head.pth').is_file())
    elif name == 'fooocus_expansion':
        folders.sort(key=lambda p: not has_expansion(p))
    elif name == 'clip_vision':
        folders.sort(key=lambda p: not any((p / filename).is_file() for filename in
                                           ('clip_vision_vit_h.safetensors', 'clip_vision_h.safetensors')))
    elif name == 'controlnet':
        adapters = ('ip-adapter-plus_sdxl_vit-h', 'ip-adapter-plus-face_sdxl_vit-h')
        folders.sort(key=lambda p: -sum(any((p / (stem + ext)).is_file() for ext in ('.bin', '.safetensors'))
                                        for stem in adapters))
    data['path_' + name] = str(next(iter(folders), empty))

# Override the old portable benchmark preset without modifying the host preset.
from modules import flags
offset = 'sd_xl_offset_example-lora_1.0.safetensors'
installed = any((folder / offset).is_file() for folder in loras)
styles = ['Fooocus Enhance', 'Fooocus Sharp']
if has_expansion(Path(data['path_fooocus_expansion'])):
    styles.insert(0, 'Fooocus V2')
else:
    print('Fooocus V2: lokale Prompt-Erweiterung fehlt, starte ohne diesen Stil.')
data.update(default_sampler=flags.factory_default_sampler, default_scheduler=flags.factory_default_scheduler,
            default_performance=flags.Performance.SPEED.value, default_overwrite_step=-1,
            default_cfg_scale=4.0, default_sample_sharpness=2.0, default_clip_skip=2,
            default_aspect_ratio='1152*896', default_image_number=2, default_styles=styles,
            default_loras=[[True, offset if installed else 'None', .1 if installed else 1.0]]
                          + [[True, 'None', 1.0] for _ in range(4)],
            default_advanced_checkbox=False)
config_file = Path(os.environ['config_path'])
if config_file.is_file():
    # Keep explicit "Set as default" choices on later starts.
    saved = json.loads(config_file.read_text(encoding='utf-8-sig'))
    for key in ('default_sampler', 'default_scheduler'):
        if key in saved:
            data[key] = saved[key]
config_file.write_text(json.dumps(data, indent=2), encoding='utf-8')
print('CLIP Vision:', data['path_clip_vision'])
print('IP-Adapter:', data['path_controlnet'])
sys.argv = [str(app / 'launch.py'), '--sd-cpp', str(cli), '--disable-model-download',
            '--disable-analytics', '--performance-log', 'vergleich.jsonl', '--performance-run-label', label,
            '--temp-path', str(test / 'Temp')]
edit_cli = test / mode / 'fooocus-cli.exe'
if edit_cli.is_file():
    sys.argv.extend(['--sd-cpp-inpaint', str(edit_cli)])
    print('Fooocus Inpaint (CPP):', data['path_inpaint'])
import torch
if mode == 'cpu' or not torch.cuda.is_available():
    sys.argv.append('--always-cpu')
import launch

