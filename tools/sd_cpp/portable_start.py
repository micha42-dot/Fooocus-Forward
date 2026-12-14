"""Install as test_start.py beside the portable test BATs. Use the existing Python runtime."""
import json
import os
from pathlib import Path
import subprocess
import sys

test = Path(__file__).resolve().parent
app = test / 'Fooocus'
mode = sys.argv[1]
if mode not in ('vulkan', 'cpu', 'check'):
    raise SystemExit('Unknown test mode.')
os.chdir(app)
sys.path.insert(0, str(app))
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['config_path'] = str(test / 'Test-Konfiguration.txt')
os.environ['config_example_path'] = str(test / 'Test-Konfiguration-Beispiel.txt')
os.environ['path_outputs'] = str(app / 'outputs')
print('Ausgabeordner:', os.environ['path_outputs'])
os.environ.pop('path_checkpoints', None)
if mode == 'check':
    codes = []
    for device in ('vulkan', 'cpu'):
        print(f'Pruefe {device} ...', flush=True)
        codes.append(subprocess.call([sys.executable, '-s', str(app / 'tools' / 'check_sd_cpp.py'),
                                      str(test / device / 'sd-cli.exe')]))
    raise SystemExit(int(any(codes)))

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
for name in ('embeddings', 'vae_approx', 'vae', 'upscale_models', 'inpaint',
             'controlnet', 'clip_vision', 'fooocus_expansion', 'safety_checker', 'sam'):
    subdir = 'prompt_expansion/fooocus_expansion' if name == 'fooocus_expansion' else name
    folders = [p for host in hosts for p in configured_folders(host, 'path_' + name)]
    folders.extend(root / subdir for root in roots if (root / subdir).is_dir())
    if name == 'inpaint':
        folders.sort(key=lambda p: not (p / 'fooocus_inpaint_head.pth').is_file())
    elif name == 'clip_vision':
        folders.sort(key=lambda p: not any((p / filename).is_file() for filename in
                                           ('clip_vision_vit_h.safetensors', 'clip_vision_h.safetensors')))
    elif name == 'controlnet':
        adapters = ('ip-adapter-plus_sdxl_vit-h', 'ip-adapter-plus-face_sdxl_vit-h')
        folders.sort(key=lambda p: -sum(any((p / (stem + ext)).is_file() for ext in ('.bin', '.safetensors'))
                                        for stem in adapters))
    data['path_' + name] = str(next(iter(folders), empty))
Path(os.environ['config_path']).write_text(json.dumps(data, indent=2), encoding='utf-8')
print('CLIP Vision:', data['path_clip_vision'])
print('IP-Adapter:', data['path_controlnet'])
cli = test / mode / 'sd-cli.exe'
if not cli.is_file():
    raise SystemExit(f'Datei fehlt: {cli}')
sys.argv = [str(app / 'launch.py'), '--sd-cpp', str(cli), '--disable-model-download',
            '--disable-analytics', '--performance-log', 'vergleich.jsonl', '--performance-run-label', mode,
            '--temp-path', str(test / 'Temp')]
edit_cli = test / mode / 'fooocus-cli.exe'
if edit_cli.is_file():
    sys.argv.extend(['--sd-cpp-inpaint', str(edit_cli)])
    print('Fooocus Inpaint (CPP):', data['path_inpaint'])
import torch
if mode == 'cpu' or not torch.cuda.is_available():
    sys.argv.append('--always-cpu')
import launch

