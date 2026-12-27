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

# The helper is shipped with every full installation and uses only the standard
# library. A lone copied launcher retains the same pin as a fallback.
CPP_VERSION = '1265'
CPP_COMMIT = '7138cbe'
CPP_SUFFIX = '-1265'
TEST_VERSION, TEST_COMMIT = '1307', '0a45f1e'
if (app / 'modules/sd_cpp_helper.py').is_file():
    sys.path.insert(0, str(app))
    try:
        from modules.sd_cpp_helper import CPP_COMMIT, CPP_VERSION, TEST_COMMIT, TEST_VERSION
        CPP_SUFFIX = '-' + CPP_VERSION
    except ImportError:
        pass

parser = argparse.ArgumentParser(description=__doc__)
devices = ('cuda', 'vulkan', 'cpu')
parser.add_argument('mode', nargs='?', default='cuda', choices=(*devices, 'check'))
parser.add_argument('--check', action='store_true', help='Check the selected device without starting Fooocus.')
parser.add_argument('--no-mmap', action='store_true', help='Use normal read operations for CUDA benchmarking.')
parser.add_argument('--conv-off', action='store_true', help='Test CUDA SDXL without direct UNet convolution.')
versions = {CPP_VERSION: CPP_COMMIT, TEST_VERSION: TEST_COMMIT}
selection = parser.add_mutually_exclusive_group()
for version in versions:
    selection.add_argument(f'--cpp-{version}', action='store_const', dest='version', const=version,
                           help=f'Select the installed CPP {version} runtime for this launch.')
    selection.add_argument(f'--install-cpp-{version}', action='store_const', dest='install', const=version,
                           help=f'Download and verify CPP {version} without replacing other versions.')
parser.add_argument('--auto-fit', action='store_true', help='Test automatic weight placement for split models.')
options = parser.parse_args()
mode = options.mode
if options.conv_off and (mode != 'cuda' or os.environ.get('FOOOCUS_CPP_BATCH_CFG') == '1'):
    parser.error('Use Start-CPP.bat --conv-off with the standard CUDA launcher.')
if not (app / 'launch.py').is_file():
    raise SystemExit('Fooocus/launch.py fehlt. Das CPP-Paket neben run.bat entpacken.')
if (options.version or options.install) and mode not in ('cuda', 'vulkan'):
    parser.error('Select CUDA or Vulkan for a versioned CPP runtime.')


def runtime_files(device):
    return ('sd-cli.exe', 'stable-diffusion.dll', f'ggml-{device}.dll', 'stable-diffusion.cpp.txt')


def automatic_runtime(device):
    """Prefer the stable pin. A code-only update can also encounter just the other build."""
    if device == 'cpu':
        return None
    folders = [test / f'{device}-{v}' for v in versions]
    present = [folder for folder in folders if folder.is_dir()]
    for folder in present:
        if all((folder / name).is_file() for name in runtime_files(device)):
            if folder != present[0]:
                print(f'[CPP runtime] Incomplete {present[0].name}. Using {folder.name}.')
            return folder.name
    # Keep the existing actionable error for an incomplete installation.
    return present[0].name if present else None


if mode == 'check':
    installed = [device for device in devices if (test / device / 'sd-cli.exe').is_file()
                 or automatic_runtime(device)]
    if not installed:
        raise SystemExit('Kein CPP-Paket gefunden. Standard ist CUDA.')
    codes = [subprocess.call([sys.executable, '-B', '-s', str(Path(__file__).resolve()), device, '--check'])
             for device in installed]
    raise SystemExit(int(any(codes)))
if options.install:
    sys.path.insert(0, str(app))
    from tools.sd_cpp.install_runtime import install_runtime

    try:
        folder = install_runtime(test, mode, options.install)
    except (OSError, ValueError) as error:
        raise SystemExit(f'CPP {options.install} installation failed: {error}') from error
    print(f'CPP {options.install} installed in {folder}. Select it with --cpp-{options.install}.')
    raise SystemExit(0)

graphs = mode == 'cuda' and os.environ.get('FOOOCUS_CPP_GRAPHS') == '1'
runtime = f'{mode}-{options.version}' if options.version else (
    os.environ.get('FOOOCUS_CPP_RUNTIME') if mode in ('cuda', 'vulkan') else None)
# A versioned directory keeps the old CLI, its plug-ins and any custom build intact.
if not runtime and not graphs:
    runtime = automatic_runtime(mode)
if runtime:
    import re
    if not re.fullmatch(mode + r'[\w\-]*', runtime):
        raise SystemExit(f'FOOOCUS_CPP_RUNTIME expects a {mode} runtime folder name, such as {mode}{CPP_SUFFIX}.')
    if graphs:
        raise SystemExit('FOOOCUS_CPP_RUNTIME und der Graphs-Build schliessen sich aus.')
cli = test / (runtime or ('cuda-graphs' if graphs else mode)) / 'sd-cli.exe'
if not cli.is_file():
    raise SystemExit(f'Datei fehlt: {cli}. Das {mode.upper()}-Paket neben run.bat entpacken.')
selected = next((v for v in versions if runtime == f'{mode}-{v}'), None)
if selected:
    CPP_VERSION, CPP_COMMIT = selected, versions[selected]
    os.environ['FOOOCUS_CPP_RUNTIME_TAG'] = CPP_COMMIT
    for filename in runtime_files(mode):
        if not (cli.parent / filename).is_file():
            raise SystemExit(f'Incomplete CPP {CPP_VERSION} runtime: missing {cli.parent / filename}. Re-extract the package.')
    print(f'[CPP runtime] {CPP_VERSION} ({CPP_COMMIT}) in {runtime}.', flush=True)
else:
    os.environ.pop('FOOOCUS_CPP_RUNTIME_TAG', None)
if mode in ('cuda', 'vulkan') and not runtime and not graphs:
    print(f'[CPP runtime] Using existing {mode} folder. To upgrade, run '
          f'{"Start-CPP" if mode == "cuda" else "Start-Vulkan"}.bat --install-cpp-1265.')
# A separate executable implements the optional Fooocus inpaint patch. Keep
# it in its own directory, next to its matching ggml libraries.
edit_folders = [cli.parent]
if selected:
    edit_folders.extend(test / f'{mode}-{v}' for v in versions if v != selected)
edit_folders.append(test / mode)
edit_cli = next((p / 'fooocus-cli.exe' for p in edit_folders if (p / 'fooocus-cli.exe').is_file()), None)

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
            f'aus dem sd.cpp-Release master-{CPP_VERSION}-{CPP_COMMIT} direkt in den Ordner {cli.parent.name} entpacken.')
    for folder in (cli.parent, torch_lib):
        if all((folder / name).is_file() for name in runtime):
            print('[CUDA] Laufzeit gefunden:', folder, flush=True)
            return hint
    if selected:
        # Never put another runtime's ggml libraries on PATH. Expose only
        # NVIDIA's three DLLs via process-lifetime hard links on the same drive.
        import atexit
        import tempfile
        previous = [test / f'cuda-{v}' for v in versions if v != selected] + [test / 'cuda']
        for folder in previous:
            if not all((folder / name).is_file() for name in runtime):
                continue
            links = None
            try:
                links = tempfile.TemporaryDirectory(prefix='.cpp-cuda-', dir=test, ignore_cleanup_errors=True)
                for name in runtime:
                    os.link(folder / name, Path(links.name) / name)
            except OSError as error:
                if links is not None:
                    links.cleanup()
                if folder != test / 'cuda':
                    print(f'[CUDA] Cannot isolate CUDA libraries from {folder}: {error}')
                    continue
                # Preserve the old portable layout on filesystems without
                # hard links. Never expose a different versioned build.
                print(f'[CUDA] Warning: hard links unavailable. Using legacy {folder} last on PATH.')
                os.environ['PATH'] = os.environ.get('PATH', '') + os.pathsep + str(folder)
            else:
                # The CPP helper registers its exit handler later and stops first.
                atexit.register(links.cleanup)
                os.environ['PATH'] = links.name + os.pathsep + os.environ.get('PATH', '')
            print('[CUDA] Laufzeit gefunden:', folder, flush=True)
            return hint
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
    print(f'[{mode.upper()}] {cli.stem}:', matches[0], flush=True)


def check_companion(path):
    if not path:
        print('[CPP] Optional Fooocus Inpaint companion not installed.')
        return
    print(f'[CPP] Fooocus Inpaint companion: {path}')
    try:
        version = subprocess.run([str(path), '--version'], cwd=path.parent, capture_output=True,
                                 timeout=30, encoding='utf-8', errors='replace')
        reported = (version.stdout + version.stderr).strip()
        if version.returncode or 'fooocus-inpaint-1' not in reported or '999f489' not in reported:
            print(f'[CPP] Warning: unrecognized optional Inpaint companion ({reported[:180]}).')
            return
        print(f'[CPP] Inpaint version: {reported[:180]}')
        check_device(path, mode, 'Check the Inpaint companion and its local libraries.')
    except (OSError, subprocess.TimeoutExpired, SystemExit) as exc:
        print(f'[CPP] Warning: optional Inpaint companion check failed: {exc}')


if mode == 'cuda' or options.check or selected == TEST_VERSION:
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
if options.check or selected == TEST_VERSION:
    if selected:
        # A partial archive merge can leave the CLI and helper on different
        # revisions even when both pass the GPU device probe.
        try:
            version_info = subprocess.run([str(cli), '--version'], cwd=cli.parent, capture_output=True,
                                          timeout=30, encoding='utf-8', errors='replace')
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f'CPP {CPP_VERSION} CLI check failed: {exc}') from exc
        if version_info.returncode or f'commit {CPP_COMMIT}' not in version_info.stdout + version_info.stderr:
            raise SystemExit(f'CPP {CPP_VERSION} CLI mismatch. Re-extract the matching runtime archive.')
        probe = [sys.executable, '-I', '-S', '-B', str(app / 'modules/sd_cpp_helper.py'),
                 str(cli.with_name('stable-diffusion.dll')), '--check']
        try:
            result = subprocess.run(probe, cwd=cli.parent, capture_output=True, timeout=60,
                                    encoding='utf-8', errors='replace')
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f'CPP {CPP_VERSION} C API check failed: {exc}') from exc
        if result.returncode or f'CPP C API: {CPP_COMMIT}' not in result.stdout.splitlines():
            raise SystemExit(f'CPP {CPP_VERSION} C API check failed. Check the DLLs and helper. ' + result.stderr[-500:])
        print(f'[CPP] C API {CPP_COMMIT} OK.')
    if options.check:
        check_companion(edit_cli)
        raise SystemExit(0)

use_mmap = mode == 'cuda' and not options.no_mmap
os.environ['FOOOCUS_CPP_DEVICE'] = mode
os.environ['FOOOCUS_CPP_MMAP'] = '1' if use_mmap else '0'
os.environ['FOOOCUS_CPP_CONV_OFF'] = '1' if options.conv_off else '0'
label = 'cuda-mmap' if use_mmap else mode
if options.auto_fit:
    os.environ['FOOOCUS_CPP_PLACEMENT'] = 'auto'
placement = os.environ.get('FOOOCUS_CPP_PLACEMENT', 'cpu')
if placement not in ('cpu', 'auto'):
    raise SystemExit('FOOOCUS_CPP_PLACEMENT expects cpu or auto.')
if placement == 'auto':
    label += '-autofit'
    print('[CPP] Testing automatic weight placement for split models.')
if os.environ.get('FOOOCUS_CPP_LORA_REUSE') == '1':
    label += '-lora-reuse'
    print('[CPP] Experimental LoRA multiplier reuse. Compare image details against a fresh context.')
if graphs:
    label += '-graphs'
if runtime:
    label += '-' + runtime
    if not selected:
        print(f'[CPP runtime] Using custom runtime folder {runtime}.')
if kv:
    label += '-kv2'
speed = os.environ.get('FOOOCUS_CPP_SPEED') if mode == 'cuda' else None
speed_modes = ('cfg60', 'sage', 'int8', 'spectrum', 'int8-spectrum', 'sage-spectrum')
if speed and speed != 'none' and speed not in speed_modes:
    raise SystemExit('FOOOCUS_CPP_SPEED erwartet none, cfg60, sage, int8, spectrum, '
                     'int8-spectrum oder sage-spectrum.')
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
if speed in speed_modes:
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

def read_host_config(host):
    try:
        config = json.loads((host / 'config.txt').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def configured_folders(host, key):
    paths = host_configs[host].get(key, [])
    return [host / value for value in (paths if isinstance(paths, list) else [paths])
            if isinstance(value, str) and value and (host / value).is_dir()]

hosts = tuple(dict.fromkeys((test.parent / 'Fooocus', app, test, test.parent)))
host_configs = {host: read_host_config(host) for host in hosts}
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
            if not roots:
                (path / 'checkpoints').mkdir(exist_ok=True)
            roots.append(path)
            add_location(path / 'checkpoints')
else:
    for host in hosts:
        if (host / 'launch.py').is_file() or host == test.parent / 'Fooocus':
            for path in configured_folders(host, 'path_checkpoints'):
                add_location(path)
        add_location(host / 'models' / 'checkpoints')
        roots.append(host / 'models')
roots = list(dict.fromkeys(roots))
locations = list(dict.fromkeys(locations))
if not locations:
    locations.append(str((roots[0] if paths else app / 'models') / 'checkpoints'))
    Path(locations[0]).mkdir(parents=True, exist_ok=True)
print('Checkpoints:', locations)

# Fooocus creates default model directories for missing optional components.
# Give those components an empty test directory instead.
empty = test / 'Temp' / 'Leer'
empty.mkdir(parents=True, exist_ok=True)
# A single-folder setting still needs a read-only search path for verified
# CPP assets installed before switching to a shared library.
legacy_assets = []
lora_file = test / 'LoRA-Ordner.txt'
lines = lora_file.read_text(encoding='utf-8-sig').splitlines() if lora_file.is_file() else []
loras = [Path(line.strip().strip('"')) for line in lines if line.strip()]
if loras:
    for folder in loras:
        if not folder.is_absolute() or not folder.is_dir():
            raise SystemExit(f'Ungueltiger Pfad in LoRA-Ordner.txt: {folder}')
else:
    if paths:
        (roots[0] / 'loras').mkdir(exist_ok=True)
        loras.extend(root / 'loras' for root in roots)
    for host in hosts:
        if (host / 'launch.py').is_file() or host == test.parent / 'Fooocus':
            loras.extend(configured_folders(host, 'path_loras'))
    if not paths:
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
        if paths:
            data['path_vae'] = split_folders[0]
            continue
    folders.extend(local_folders)
    if name in ('controlnet', 'clip_vision', 'upscale_models'):
        folders = [folder for folder in folders if folder.resolve() != empty.resolve()]
        if paths:
            # Explicit paths take priority even when an older installation
            # has weights. Do not write to that installation.
            primary = roots[0] / subdir
            primary.mkdir(exist_ok=True)
            folders.extend(host / 'models' / subdir for host in hosts)
            legacy_assets.extend(str(p.resolve()) for p in folders if p != primary and p.is_dir())
            data['path_' + name] = str(primary)
            continue
        if not folders:
            folder = app / 'models' / subdir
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

# Older portable installs saved reference weights in Temp/Leer.
os.environ['FOOOCUS_CPP_LEGACY_ASSETS'] = os.pathsep.join(dict.fromkeys([*legacy_assets, str(empty)]))

# Override the old portable benchmark preset without modifying the host preset.
from modules import flags
from modules.config_persistence import ConfigPersistenceError, write_portable_config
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
try:
    write_portable_config(config_file, data)
except ConfigPersistenceError as error:
    raise SystemExit(f'Cannot refresh {config_file}: {error}') from error
print('CLIP Vision:', data['path_clip_vision'])
print('IP-Adapter:', data['path_controlnet'])
sys.argv = [str(app / 'launch.py'), '--sd-cpp', str(cli), '--disable-model-download',
            '--disable-analytics', '--performance-log', 'vergleich.jsonl', '--performance-run-label', label,
            '--temp-path', str(test / 'Temp')]
if edit_cli:
    sys.argv.extend(['--sd-cpp-inpaint', str(edit_cli)])
    print('Fooocus Inpaint (CPP):', data['path_inpaint'])
import torch
if mode == 'cpu' or not torch.cuda.is_available():
    sys.argv.append('--always-cpu')
import launch

