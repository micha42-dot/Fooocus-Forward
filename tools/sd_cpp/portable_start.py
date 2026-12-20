"""Portable CPP launcher. Each package installs its own test_<backend>.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

test = Path(__file__).resolve().parent
app = test / 'Fooocus'
manifest = test / 'BUILD-INFO.json'
if manifest.is_file():
    try:
        info = json.loads(manifest.read_text(encoding='utf-8-sig'))
        if info.get('sync_id'):
            import hashlib
            print('[Forward] Local sync', info['sync_id'])
            # Check only small, known paths. No model or runtime reads here.
            for relative in (Path(__file__).name, 'Fooocus/webui.py', 'Fooocus/modules/async_worker.py',
                             'Fooocus/modules/sd_cpp.py', 'Fooocus/modules/sd_cpp_finish.py'):
                path = test / relative
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != info['files'].get(relative):
                    print('[Forward] Mixed sync files detected. Reapply the latest complete sync ZIP.')
                    break
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        print('[Forward] Could not verify the local sync manifest.')
parser = argparse.ArgumentParser(description=__doc__)
devices = ('cuda', 'vulkan', 'cpu')
parser.add_argument('mode', nargs='?', default='cuda', choices=(*devices, 'check'))
parser.add_argument('--check', action='store_true', help='Check the selected device without starting Fooocus.')
parser.add_argument('--no-mmap', action='store_true', help='Use normal read operations for CUDA benchmarking.')
parser.add_argument('--conv-off', action='store_true', help='Test CUDA SDXL without direct UNet convolution.')
parser.add_argument('--cpp-1265', action='store_true', help='Require the CPP 1265 runtime.')
parser.add_argument('--install-cpp-1265', action='store_true', help='Download and verify CPP 1265 alongside an older installation.')
options = parser.parse_args()
mode = options.mode
if options.conv_off and (mode != 'cuda' or os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1'):
    parser.error('Use Start-CPP.bat --conv-off with the standard CUDA launcher.')
if not (app / 'launch.py').is_file():
    raise SystemExit('Fooocus/launch.py fehlt. Das CPP-Paket neben run.bat entpacken.')
if mode == 'check':
    installed = [device for device in devices if (test / device / 'sd-cli.exe').is_file()
                 or (device != 'cpu' and (test / (device + '-1265') / 'sd-cli.exe').is_file())]
    if not installed:
        raise SystemExit('Kein CPP-Paket gefunden. Standard ist CUDA.')
    codes = [subprocess.call([sys.executable, '-B', '-s', str(Path(__file__).resolve()), device, '--check'])
             for device in installed]
    raise SystemExit(int(any(codes)))
if (options.cpp_1265 or options.install_cpp_1265) and mode not in ('cuda', 'vulkan'):
    parser.error('CPP 1265 is available for CUDA and Vulkan.')
if options.install_cpp_1265:
    sys.path.insert(0, str(app))
    from tools.sd_cpp.install_runtime import install_runtime

    try:
        folder = install_runtime(test, mode)
    except (OSError, ValueError) as error:
        raise SystemExit(f'CPP 1265 installation failed: {error}') from error
    print(f'CPP 1265 installed in {folder}. Restart normally.')
    raise SystemExit(0)

graphs = mode == 'cuda' and os.environ.get('FOOOCUS_CPP_GRAPHS') == '1'
runtime = mode + '-1265' if options.cpp_1265 else (
    os.environ.get('FOOOCUS_CPP_RUNTIME') if mode in ('cuda', 'vulkan') else None)
# A versioned directory keeps the old CLI, its plug-ins and any custom build intact.
if not runtime and not graphs and mode in ('cuda', 'vulkan') and (test / (mode + '-1265')).is_dir():
    runtime = mode + '-1265'
if runtime:
    import re
    if not re.fullmatch(mode + r'[\w\-]*', runtime):
        raise SystemExit(f'FOOOCUS_CPP_RUNTIME expects a {mode} runtime folder name, such as {mode}-1265.')
    if graphs:
        raise SystemExit('FOOOCUS_CPP_RUNTIME und der Graphs-Build schliessen sich aus.')
cli = test / (runtime or ('cuda-graphs' if graphs else mode)) / 'sd-cli.exe'
if not cli.is_file():
    raise SystemExit(f'Datei fehlt: {cli}. Das {mode.upper()}-Paket neben run.bat entpacken.')
is_1265 = runtime == mode + '-1265'
if is_1265:
    for filename in ('stable-diffusion.dll', f'ggml-{mode}.dll', 'stable-diffusion.cpp.txt'):
        if not (cli.parent / filename).is_file():
            raise SystemExit(f'Incomplete CPP 1265 runtime: missing {cli.parent / filename}. Re-extract the package.')
    print(f'[CPP runtime] 1265 (7138cbe) in {runtime}.', flush=True)
elif mode in ('cuda', 'vulkan') and not runtime and not graphs:
    print(f'[CPP runtime] Using existing {mode} folder. To upgrade, run '
          f'{"Start-CPP" if mode == "cuda" else "Start-Vulkan"}.bat --install-cpp-1265.')
os.chdir(app)
sys.path.insert(0, str(app))
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['FOOOCUS_CPP_PORTABLE'] = '1'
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
            f'aus dem sd.cpp-Release master-1265-7138cbe direkt in den Ordner {cli.parent.name} entpacken.')
    # A previous portable install may keep NVIDIA's three CUDA DLLs next to the old CLI.
    previous = test / 'cuda'
    if is_1265 and all((previous / name).is_file() for name in runtime):
        os.environ['PATH'] += os.pathsep + str(previous)
    for folder in (cli.parent, torch_lib, previous) if is_1265 else (cli.parent, torch_lib):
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
kv = mode == 'cuda' and os.environ.get('FOOOCUS_CPP_KV') == '1'
if kv:
    import torch
    if torch.cuda.get_device_capability(0) < (7, 5) or torch.cuda.device_count() != 1:
        raise SystemExit('Der KV-Test braucht eine einzelne NVIDIA-GPU ab SM75. Bitte Start-CPP.bat verwenden.')
    if graphs or options.conv_off or not (cli.parent / 'forward-kv.dll').is_file():
        raise SystemExit('KV-Test braucht cuda/forward-kv.dll und den normalen CUDA-Ordner.')
    check_device(cli.with_name('forward-kv.exe'), mode, 'KV-Testpaket neben run.bat entpacken.')
    print('[CPP KV] SDXL text cache enabled. Compare SDXL or generate text images with UCache and tiled VAE off.')
if options.check:
    if is_1265:
        probe = [sys.executable, '-I', '-S', '-B', str(app / 'modules/sd_cpp_helper.py'),
                 str(cli.with_name('stable-diffusion.dll')), '--check']
        try:
            result = subprocess.run(probe, cwd=cli.parent, capture_output=True, timeout=60,
                                    encoding='utf-8', errors='replace')
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f'CPP 1265 C API check failed: {exc}') from exc
        if result.returncode or 'CPP C API: 7138cbe' not in result.stdout.splitlines():
            raise SystemExit('CPP 1265 C API check failed. Check the DLLs and helper. ' + result.stderr[-500:])
        print('[CPP] C API 7138cbe OK.')
    raise SystemExit(0)

use_mmap = mode == 'cuda' and not options.no_mmap
os.environ['FOOOCUS_CPP_DEVICE'] = mode
if is_1265:
    os.environ['FOOOCUS_CPP_RUNTIME_TAG'] = '7138cbe'
else:
    os.environ.pop('FOOOCUS_CPP_RUNTIME_TAG', None)
os.environ['FOOOCUS_CPP_MMAP'] = '1' if use_mmap else '0'
os.environ['FOOOCUS_CPP_CONV_OFF'] = '1' if options.conv_off else '0'
label = 'cuda-mmap' if use_mmap else mode
if graphs:
    label += '-graphs'
if runtime:
    label += '-' + runtime
    if not is_1265:
        print(f'[CPP runtime] Using the pinned official build in {runtime}. Compare with Start-CPP.bat.')
if kv:
    label += '-kv2'
speed = os.environ.get('FOOOCUS_CPP_SPEED') if mode == 'cuda' else None
if speed in ('sage', 'sage-spectrum', 'int8', 'int8-spectrum'):
    import torch
    required = (8, 0) if speed in ('sage', 'sage-spectrum') else (7, 5)
    if any(torch.cuda.get_device_capability(i) < required for i in range(torch.cuda.device_count())):
        print(f'[CPP speed] {speed} needs SM{required[0]}{required[1]} or newer. Using automatic attention.')
        if speed in ('int8-spectrum', 'sage-spectrum'):
            speed = os.environ['FOOOCUS_CPP_SPEED'] = 'spectrum'
            print('[CPP speed] Using Spectrum Light alone.')
        else:
            os.environ.pop('FOOOCUS_CPP_SPEED', None)
            speed = None
if speed in ('cfg60', 'sage', 'sage-spectrum', 'int8', 'spectrum', 'int8-spectrum'):
    label += '-' + speed.replace('spectrum', 'spectrum-' + (os.environ.get('FOOOCUS_CPP_SPECTRUM') or 'light'))
    print('[CPP speed] Experimental:', speed, '- image details can change.')
    print('[CPP speed] IMPORTANT: Compare SDXL ignores speed experiments. Select '
          'stable-diffusion.cpp as generation backend and generate 2 images.')
spectrum_profile = os.environ.get('FOOOCUS_CPP_SPECTRUM') if mode == 'cuda' else None
if spectrum_profile:
    if spectrum_profile not in ('medium', 'bold'):
        raise SystemExit('FOOOCUS_CPP_SPECTRUM erwartet medium oder bold.')
    print(f'[CPP speed] Spectrum profile {spectrum_profile}: more forecast steps than Spectrum Light.')
idle = os.environ.get('FOOOCUS_CPP_IDLE') if mode == 'cuda' else None
if idle and not idle.strip().isdigit():
    raise SystemExit('FOOOCUS_CPP_IDLE erwartet Sekunden zwischen 15 und 900.')
elif idle:
    print(f'[CPP session] Warm context kept for up to {int(idle)} idle seconds.')
if mode == 'cuda' and os.environ.get('FOOOCUS_CPP_PROFILE') == '1':
    label += '-profile'
    print('[CPP profile] Runtime:', cli.parent.name)
conv_direct = os.environ.get('FOOOCUS_CPP_CONV_DIRECT') if mode == 'cuda' else None
if conv_direct in ('on', 'off', 'vae-off'):
    label += '-conv-' + conv_direct
    print(f'[CPP conv] Convolution forced to {conv_direct}. Compare with the automatic selection.')
elif conv_direct:
    raise SystemExit('FOOOCUS_CPP_CONV_DIRECT erwartet on, off oder vae-off.')
linear_i8 = os.environ.get('FOOOCUS_CPP_LINEAR') if mode == 'cuda' else None
if linear_i8 == 'i8':
    label += '-linear-i8'
    print('[CPP speed] INT8 linear layers for diffusion. Hadamard-rotated INT8 GEMMs.')
elif linear_i8:
    raise SystemExit('FOOOCUS_CPP_LINEAR erwartet i8.')
quant = os.environ.get('FOOOCUS_CPP_QUANT') if mode == 'cuda' else None
if quant in ('q8_0', 'q6_K', 'q5_K', 'q4_K'):
    label += '-quant-' + quant
    print(f'[CPP quant] UNet weights convert to {quant} at load. Conversion adds cold-start time.')
elif quant:
    raise SystemExit('FOOOCUS_CPP_QUANT erwartet q8_0, q6_K, q5_K oder q4_K.')
unbatch = os.environ.get('FOOOCUS_CPP_UNBATCH') if mode == 'cuda' else None
if unbatch == '1':
    label += '-unbatch'
    print('[CPP speed] Separate CFG branches: engine batching disabled.')
    print('[CPP speed] IMPORTANT: Compare SDXL keeps its own standard path. Select '
          'stable-diffusion.cpp as generation backend and generate 2 images.')
elif unbatch:
    raise SystemExit('FOOOCUS_CPP_UNBATCH erwartet 1.')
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
        is_checkpoint_folder = path.name.lower() == 'checkpoints' or (
            not any((path / folder).is_dir() for folder in ('checkpoints', 'diffusion_models', 'text_encoders', 'vae'))
            and any(p.is_file() and p.suffix.lower() in ('.safetensors', '.ckpt', '.pth', '.bin')
                    for p in path.iterdir()))
        if is_checkpoint_folder:
            roots.append(path.parent)
            add_location(path)
        else:
            roots.append(path)
            add_location(path / 'checkpoints')
else:
    for host in hosts:
        if (host / 'launch.py').is_file() or host == test.parent / 'Fooocus':
            for path in configured_folders(host, 'path_checkpoints'):
                add_location(path)
        add_location(host / 'models' / 'checkpoints')
        roots.append(host / 'models')
locations = list(dict.fromkeys(locations))
if not locations:
    locations.append(str((roots[0] if paths else app / 'models') / 'checkpoints'))
    Path(locations[0]).mkdir(parents=True, exist_ok=True)
print('Checkpoints:', locations)

# Fooocus creates default model directories for missing optional components.
# Give those components an empty test directory instead.
empty = test / 'Temp' / 'Leer'
empty.mkdir(parents=True, exist_ok=True)
# Older portable installs saved reference weights here. Only read verified
# catalog files from it, never use it for new downloads.
os.environ['FOOOCUS_CPP_LEGACY_ASSETS'] = str(empty)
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
if not loras or not any(folder.is_dir() for folder in loras):
    local_loras = ((roots[0] if paths else app / 'models') / 'loras')
    local_loras.mkdir(parents=True, exist_ok=True)
    loras.append(local_loras)
loras = list(dict.fromkeys(folder.resolve() for folder in loras if folder.is_dir()))
print('LoRAs:', [str(folder) for folder in loras] or 'Kein Ordner gefunden. Pfad in LoRA-Ordner.txt eintragen.')
data = {'path_checkpoints': locations, 'path_loras': [str(path) for path in loras or [empty]]}

def has_expansion(folder):
    return ((folder / 'positive.txt').is_file() and (folder / 'config.json').is_file()
            and any((folder / f).is_file() for f in ('model.safetensors', 'pytorch_model.bin'))
            and ((folder / 'tokenizer.json').is_file()
                 or ((folder / 'vocab.json').is_file() and (folder / 'merges.txt').is_file())))


for name in ('diffusion_models', 'text_encoders', 'embeddings', 'vae_approx', 'vae', 'upscale_models', 'inpaint',
             'controlnet', 'clip_vision', 'fooocus_expansion', 'safety_checker', 'sam'):
    subdir = 'prompt_expansion/fooocus_expansion' if name == 'fooocus_expansion' else name
    folders = [p for host in hosts for p in configured_folders(host, 'path_' + name)]
    local_folders = [root / subdir for root in roots if (root / subdir).is_dir()]
    if name in ('diffusion_models', 'text_encoders', 'vae'):
        preferred = (roots[0] if paths else app / 'models') / subdir
        if not (paths or local_folders or folders) or paths:
            preferred.mkdir(parents=True, exist_ok=True)
            local_folders.insert(0, preferred)
        # A shared library remains the download destination. Also look for
        # previously installed local components and ComfyUI's legacy clip folder.
        search_roots = [*roots, app / 'models']
        fallback = [root / subdir for root in search_roots if (root / subdir).is_dir()]
        if name == 'text_encoders':
            fallback.extend(root / 'clip' for root in search_roots if (root / 'clip').is_dir())
        split_folders = list(dict.fromkeys(str(p.resolve()) for p in local_folders + folders + fallback))
        if name != 'vae':
            data['path_' + name] = split_folders
            continue
        data['path_z_image_vae'] = split_folders
    folders.extend(local_folders)
    if name in ('controlnet', 'clip_vision', 'upscale_models'):
        folders = [folder for folder in folders if folder.resolve() != empty.resolve()]
    if name in ('controlnet', 'clip_vision', 'upscale_models') and not folders:
        # Model Downloads needs a persistent destination on a clean install.
        folder = (roots[0] if paths else app / 'models') / subdir
        folder.mkdir(parents=True, exist_ok=True)
        folders.append(folder)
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
edit_cli = cli.with_name('fooocus-cli.exe')
if not edit_cli.is_file():
    edit_cli = test / mode / 'fooocus-cli.exe'
if edit_cli.is_file():
    sys.argv.extend(['--sd-cpp-inpaint', str(edit_cli)])
    print('Fooocus Inpaint (CPP):', data['path_inpaint'])
import torch
if mode == 'cpu' or not torch.cuda.is_available():
    sys.argv.append('--always-cpu')
import launch

