"""Build source and Windows release ZIPs from one committed Git revision."""

import argparse
import ast
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


if __package__:
    from .sd_cpp.install_runtime import (ASSETS, COMMIT, TAG, VERSION, archive_name,
                                         launcher_for_backend, runtime_folder)
    from .sd_cpp.package_windows import LAUNCHER_ALIASES, add_runtime
else:
    from sd_cpp.install_runtime import (ASSETS, COMMIT, TAG, VERSION, archive_name,
                                        launcher_for_backend, runtime_folder)
    from sd_cpp.package_windows import LAUNCHER_ALIASES, add_runtime

ROOT = Path(__file__).resolve().parents[1]
RUNTIMES = ROOT / 'release/SDXL-Test'
CUDA_ARCHIVE = RUNTIMES / archive_name('cuda')
VULKAN_ARCHIVE = RUNTIMES / archive_name('vulkan')
INPAINT_ARCHIVE = RUNTIMES / 'SDXL-Test-Fooocus-Inpaint-CPP.zip'
LAUNCHERS = ('Start-CPP.bat', 'Start-CPP-Legacy.bat')


def git(*args):
    # On Windows, restoring os.environ can unset empty GIT_CONFIG_VALUE_*
    # entries in the CRT even though they remain in Python's environment.
    return subprocess.check_output(['git', *args], cwd=ROOT, env=dict(os.environ))


def installation_notes(product, version):
    text = rf"""{product} {version} - Windows x64, CUDA 12

Close Fooocus and extract to a separate directory. Keep Start-CPP.bat,
Start-CUDA.bat (compatibility alias), Start-CPP-Legacy.bat, test_cuda.py,
cuda-1265 and Fooocus together. Reuse an existing compatible Fooocus
python_embeded directory here or one directory above the launchers.
For a fresh installation, extract the Python archive beside Start-CPP.bat.
https://github.com/micha42-dot/Fooocus_Advanced/releases/download/Experimental/python_embeded.7z
The package reuses your Python installation and model library. The CUDA build
requires a compatible NVIDIA driver. If Windows reports missing MSVCP140.dll
or VCRUNTIME140.dll, install the Microsoft Visual C++ x64 Redistributable:
https://aka.ms/vc14/vc_redist.x64.exe

Point Modellordner.txt next to Start-CPP.bat at your existing absolute models
folder, or use Fooocus\models. Install a local SDXL or SD 1.5 checkpoint in
checkpoints. For FLUX.2 Klein, FLUX.3 Image Klein, Z-Image Turbo and Krea 2 Turbo,
use Advanced > Model Downloads or follow Modellinstallation.txt.

Start-CPP.bat --check verifies CUDA and the selected versioned CPP runtime.
It also reports the separate Fooocus Inpaint companion if installed.
Start-CPP.bat opens the UI.
Start-CPP-Legacy.bat disables experimental SDXL speed options. Select the
model under Advanced > Models > Base Model. Outputs are saved under
Fooocus\outputs. Refresh the browser after updating.

For Vulkan, extract the separately packaged add-on into this directory and
start Start-Vulkan.bat.

For local updates, extract the sync ZIP beside the existing launchers. Keep
the existing Python environment, models and runtime folders. When testing
the optional 1307 runtime, use Start-CPP.bat --cpp-1307 --check followed by
Start-CPP.bat --cpp-1307. With just the small sync you can first run
Start-CPP.bat --install-cpp-1307 to install it separately. The regular
launcher prefers a complete 1265 folder, then a complete 1307 folder.
Use --cpp-1265 or --cpp-1307 to require that exact version.
See Fooocus/docs/local-backends.md.
"""
    return text.replace('\n', '\r\n').encode('ascii')


def add_cuda(windows, folder, archive):
    add_runtime(windows, folder, archive, 'cuda')


def vulkan_addon(source, folder, archive):
    starter = launcher_for_backend(source.read('tools/sd_cpp/Start-CPP.bat'), 'vulkan')
    starter = starter.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED, compresslevel=7) as package:
        package.writestr(folder + 'Start-Vulkan.bat', starter)
        package.writestr(folder + 'test_vulkan.py', source.read('tools/sd_cpp/portable_start.py'))
        add_runtime(package, folder, archive, 'vulkan', INPAINT_ARCHIVE)
    content = buffer.getvalue()
    with ZipFile(io.BytesIO(content)) as package:
        if package.testzip() is not None:
            raise ValueError('Invalid Vulkan add-on archive.')
    return content


def validate_runtime(source):
    """Match the archived launchers to this builder without importing the selected revision."""
    installer = 'tools/sd_cpp/install_runtime.py'
    launcher = 'tools/sd_cpp/portable_start.py'
    helper = 'modules/sd_cpp_helper.py'
    hint = (f'The selected revision cannot be packaged with {TAG}. '
            'Use the release builder from the matching checkout or run python -m tools.build_sync '
            'for a local working-tree update.')
    try:
        pins = {}
        for node in ast.parse(source.read(installer)).body:
            if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ('COMMIT', 'ASSETS')):
                continue
            try:
                # Shared constants may be assigned from the helper. Only literal
                # assignments are evidence; archived Python is never executed.
                pins[node.targets[0].id] = ast.literal_eval(node.value)
            except (TypeError, ValueError):
                continue
        # Check the directory suffix and runtime probes, ignoring comments and unrelated changes.
        def literals(path):
            return {node.value for node in ast.walk(ast.parse(source.read(path))) if isinstance(node, ast.Constant)}

        launch = literals(launcher)
        accepted = literals(helper)
    except (KeyError, ValueError, SyntaxError) as exc:
        raise ValueError(hint) from exc
    suffix = '-' + TAG.split('-')[1]
    if (pins != {'COMMIT': COMMIT, 'ASSETS': ASSETS} or suffix not in launch
            or COMMIT not in launch or COMMIT.encode('ascii') not in accepted):
        raise ValueError(hint)


def validate_payload(source):
    excluded = {'.git', '.github', '.agents', '.codex', '.venv', '__pycache__', 'tmp', 'outputs', 'cache', 'release'}
    excluded_names = {'config.txt', 'config_modification_tutorial.txt', 'auth.json', 'ui-config.json',
                      'MERKLISTE.md'}
    for entry in source.infolist():
        path = PurePosixPath(entry.filename)
        if path.is_absolute() or '..' in path.parts or excluded.intersection(path.parts):
            raise ValueError(f'Unexpected release path: {path}')
        if path.name.startswith('.env') or path.name in excluded_names:
            raise ValueError(f'Local configuration in source revision: {path}')
        if path.suffix.lower() in {'.gguf', '.sft', '.part', '.safetensors', '.ckpt'}:
            raise ValueError(f'Unexpected model or partial download in release: {path}')
        if path.suffix == '.py':
            compile(source.read(entry), str(path), 'exec')
    if source.testzip() is not None:
        raise ValueError('Invalid Git source archive.')


def checked_sync(path, revision, version):
    """Only attach a complete code update from the selected clean checkout."""
    if git('rev-parse', 'HEAD').decode().strip() != revision or git('status', '--porcelain').strip():
        raise ValueError('Build the sync from the clean release commit.')
    if not __package__:
        import sys
        sys.path.insert(0, str(ROOT))
    from tools import build_sync
    expected = build_sync.payload()
    data = path.read_bytes()
    with ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read('BUILD-INFO.json'))
        if (manifest.get('version') != version or manifest.get('base_commit') != revision
                or len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected.keys()
                or any(archive.read(name) != content for name, content in expected.items())):
            raise ValueError('Sync must match the release revision and local payload.')
    return data


def write_assets(output, assets):
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as rollback:
        for name, content in assets.items():
            target = output / name
            if name == 'RELEASE-NOTES.md' and target.is_file() and target.read_bytes() == content:
                continue  # Release notes can be authored directly in the output folder.
            with target.open('xb') as stream:
                rollback.callback(target.unlink)
                stream.write(content)
        rollback.pop_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='HEAD', help='Committed Git revision to package.')
    parser.add_argument('--notes', type=Path, required=True, help='Release notes Markdown file.')
    parser.add_argument('--sync', type=Path, help='Include the verified code-only update for this revision.')
    parser.add_argument('--cuda', type=Path, default=CUDA_ARCHIVE, help='Official CPP 1265 Windows CUDA 12 archive.')
    parser.add_argument('--vulkan', nargs='?', const=VULKAN_ARCHIVE, type=Path,
                        help='Include the CPP 1265 Vulkan add-on, optionally specifying its upstream ZIP.')
    args = parser.parse_args()
    if args.ref == 'HEAD' and git('status', '--porcelain', '--untracked-files=normal').strip():
        print('WARNING: This release uses committed HEAD only. Local changes are excluded. '
              'Use python -m tools.build_sync for a working-tree test package.')
    notes = args.notes.read_bytes()
    revision = git('rev-parse', '--verify', f'{args.ref}^{{commit}}').decode().strip()
    source_bytes = git('archive', '--format=zip', revision, '--', '.', ':(exclude).github',
                       ':(exclude)AGENTS.md', ':(exclude)MERKLISTE.md',
                       ':(exclude)FOOOCUS Advanced Bat-Files.zip')

    with ZipFile(io.BytesIO(source_bytes)) as source:
        validate_runtime(source)
        validate_payload(source)
        tree = ast.parse(source.read('fooocus_version.py'))
        metadata = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ('product_name', 'version')}
        product, version = metadata['product_name'], metadata['version']
        readme = source.read('readme.md')
        sync = checked_sync(args.sync, revision, version) if args.sync else None
        stem = f'{product} {version}'.replace(' ', '-')
        folder = f'{product} {version}/'
        info = {'product': product, 'version': version, 'commit': revision, 'cpp': COMMIT, 'cuda_package_sha256': ASSETS['cuda'][2]}
        if args.vulkan:
            info['vulkan_package_sha256'] = ASSETS['vulkan'][2]
        build_info = (json.dumps(info, indent=2) + '\n').encode('utf-8')
        extras = {name: source.read('tools/sd_cpp/' + name).replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                  for name in LAUNCHERS}
        for alias, source_name in LAUNCHER_ALIASES.items():
            extras[alias] = extras[source_name]
        extras['test_cuda.py'] = source.read('tools/sd_cpp/portable_start.py')
        for tool in ('Konvertiere-ckpt.bat', 'Konvertiere-fal-LoRA.bat',
                     'convert_ckpt_standalone.py', 'convert_fal_lora_standalone.py'):
            data = source.read('tools/sd_cpp/' + tool)
            if tool.endswith('.bat'):
                data = data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
            extras['Fooocus/tools/sd_cpp/' + tool] = data
        extras['Fooocus/tools/sd_cpp/install_runtime.py'] = source.read('tools/sd_cpp/install_runtime.py')
        extras['Fooocus/tools/convert_fal_lora.py'] = source.read('tools/convert_fal_lora.py')
        extras['Modellinstallation.txt'] = source.read('docs/model-installation.txt')
        vulkan_bytes = vulkan_addon(source, folder, args.vulkan) if args.vulkan else None
        app_files = [name for name in source.namelist() if not name.startswith(('models/', 'tests/', 'tools/', '.'))
                     and not name.endswith('/') and name not in ('Dockerfile', 'docker-compose.yml', 'entrypoint.sh',
                                                                 'MERKLISTE.md')]
        extras.update({'INSTALL.txt': installation_notes(product, version),
                       'RELEASE-NOTES.md': notes, 'BUILD-INFO.json': build_info})
        windows_buffer = io.BytesIO()
        with ZipFile(windows_buffer, 'w', compression=ZIP_DEFLATED, compresslevel=7) as windows:
            for name in app_files:
                windows.writestr(folder + 'Fooocus/' + name, source.read(name))
            add_cuda(windows, folder, args.cuda)
            for name, content in extras.items():
                windows.writestr(folder + name, content)
        windows_bytes = windows_buffer.getvalue()
        with ZipFile(io.BytesIO(windows_bytes)) as windows:
            if windows.testzip() is not None:
                raise ValueError('Invalid Windows archive.')
            for name, content in extras.items():
                if windows.read(folder + name) != content:
                    raise ValueError(f'Windows launcher mismatch: {name}')
            for name in app_files:
                if windows.read(folder + 'Fooocus/' + name) != source.read(name):
                    raise ValueError(f'Windows/source mismatch: {name}')

    output = ROOT / 'release' / stem
    assets = {f'{stem}-Source.zip': source_bytes, f'{stem}-Windows-CUDA12-x64.zip': windows_bytes}
    if vulkan_bytes:
        assets[f'{stem}-Windows-Vulkan-Optional-x64.zip'] = vulkan_bytes
    if sync is not None:
        assets['Fooocus-Forward-Komplett-Sync.zip'] = sync
    assets.update({'BUILD-INFO.json': build_info, 'RELEASE-NOTES.md': notes, 'README.md': readme})
    checksums = [f'{hashlib.sha256(content).hexdigest()}  {name}' for name, content in sorted(assets.items())]
    assets['SHA256SUMS.txt'] = ('\n'.join(checksums) + '\n').encode('ascii')
    write_assets(output, assets)
    print(f'Packaged Git revision {revision}')


if __name__ == '__main__':
    main()
