"""Build source and Windows release ZIPs from one committed Git revision."""

import argparse
import ast
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
CUDA_SHA256 = 'bf7bf13990380f3c92289b37deb0bf2281609ad7a1ff5d404c89e6a3fbdc2a53'
CUDA_ARCHIVE = ROOT / 'release/SDXL-Test/SDXL-Test-CPP-CUDA12-999f489.zip'
VULKAN_ARCHIVE = ROOT / 'release/SDXL-Test/SDXL-Test-CPP-Vulkan-Optional-999f489.zip'
VULKAN_SHA256 = 'df059fefa95ca712a886a156c169b1c405900f3973c11cec3482011d3c73aeb4'
LAUNCHERS = ('Start-CPP.bat', 'Start-CPP-Legacy.bat')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def installation_notes(product, version):
    text = rf"""{product} {version} - Windows x64, CUDA 12

Close Fooocus and extract to a separate directory. Keep both Start-CPP files,
test_cuda.py, cuda and Fooocus together. Reuse an existing compatible Fooocus
python_embeded directory here or one directory above the launchers.
The package reuses your Python installation and model library. The CUDA build
requires a compatible NVIDIA driver. If Windows reports missing MSVCP140.dll
or VCRUNTIME140.dll, install the Microsoft Visual C++ x64 Redistributable:
https://aka.ms/vc14/vc_redist.x64.exe

Point Modellordner.txt next to Start-CPP.bat at your existing absolute models
folder, or use Fooocus\models. Install a local SDXL or SD 1.5 checkpoint in
checkpoints. For FLUX.2 Klein, FLUX.3 Image Klein, Z-Image Turbo and Krea 2 Turbo,
use Advanced > Model Downloads or follow Modellinstallation.txt.

Start-CPP.bat --check tests CUDA discovery. Start-CPP.bat opens the UI.
Start-CPP-Legacy.bat disables experimental SDXL speed options. Select the
model under Advanced > Models > Base Model. Outputs are saved under
Fooocus\outputs. Refresh the browser after updating.

For Vulkan, extract the separately packaged add-on into this directory and
start Start-Vulkan.bat.
"""
    return text.replace('\n', '\r\n').encode('ascii')


def add_runtime(windows, folder, archive, backend, digest_value):
    with archive.open('rb') as raw:
        digest = hashlib.sha256()
        for block in iter(lambda: raw.read(1024 * 1024), b''):
            digest.update(block)
        if digest.hexdigest() != digest_value:
            raise ValueError(f'Wrong {backend} runtime archive for 999f489.')
        raw.seek(0)
        with ZipFile(raw) as cuda:
            files = [n for n in cuda.namelist() if n.startswith(backend + '/') and n.count('/') == 1
                     and (n in (f'{backend}/sd-cli.exe', f'{backend}/fooocus-cli.exe')
                          or n.endswith(('.dll', '.txt')))]
            required = {f'{backend}/sd-cli.exe', f'{backend}/ggml-{backend}.dll',
                        f'{backend}/stable-diffusion.dll', f'{backend}/stable-diffusion.cpp.txt'}
            if backend == 'vulkan':
                required.add('vulkan/fooocus-cli.exe')
            if not required.issubset(files) or len(set(files)) != len(files):
                raise ValueError(f'Invalid or incomplete {backend} archive.')
            for name in files:
                with cuda.open(name) as src, windows.open(folder + name, 'w') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


def add_cuda(windows, folder, archive):
    add_runtime(windows, folder, archive, 'cuda', CUDA_SHA256)


def vulkan_addon(source, folder, archive):
    starter = source.read('tools/sd_cpp/Start-CPP.bat').replace(b'BACKEND=cuda', b'BACKEND=vulkan')
    starter = starter.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED, compresslevel=7) as package:
        package.writestr(folder + 'Start-Vulkan.bat', starter)
        package.writestr(folder + 'test_vulkan.py', source.read('tools/sd_cpp/portable_start.py'))
        add_runtime(package, folder, archive, 'vulkan', VULKAN_SHA256)
    content = buffer.getvalue()
    with ZipFile(io.BytesIO(content)) as package:
        if package.testzip() is not None:
            raise ValueError('Invalid Vulkan add-on archive.')
    return content


def validate_payload(source):
    excluded = {'.git', '.github', '.agents', '.codex', '.venv', '__pycache__', 'tmp', 'outputs', 'cache', 'release'}
    excluded_names = {'config.txt', 'config_modification_tutorial.txt', 'auth.json', 'ui-config.json'}
    for entry in source.infolist():
        path = PurePosixPath(entry.filename)
        if path.is_absolute() or '..' in path.parts or excluded.intersection(path.parts):
            raise ValueError(f'Unexpected release path: {path}')
        if path.name.startswith('.env') or path.name in excluded_names:
            raise ValueError(f'Local configuration in source revision: {path}')
        if path.suffix == '.py':
            compile(source.read(entry), str(path), 'exec')
    if source.testzip() is not None:
        raise ValueError('Invalid Git source archive.')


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
    parser.add_argument('--cuda', type=Path, default=CUDA_ARCHIVE, help='Pinned packaged CUDA runtime.')
    parser.add_argument('--vulkan', type=Path, help='Add the pinned optional Windows Vulkan runtime.')
    args = parser.parse_args()
    notes = args.notes.read_bytes()
    revision = git('rev-parse', '--verify', f'{args.ref}^{{commit}}').decode().strip()
    source_bytes = git('archive', '--format=zip', revision, '--', '.', ':(exclude).github',
                       ':(exclude)AGENTS.md', ':(exclude)FOOOCUS Advanced Bat-Files.zip')

    with ZipFile(io.BytesIO(source_bytes)) as source:
        validate_payload(source)
        tree = ast.parse(source.read('fooocus_version.py'))
        metadata = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ('product_name', 'version')}
        product, version = metadata['product_name'], metadata['version']
        stem = f'{product} {version}'.replace(' ', '-')
        folder = f'{product} {version}/'
        info = {'product': product, 'version': version, 'commit': revision, 'cpp': '999f489', 'cuda_package_sha256': CUDA_SHA256}
        if args.vulkan:
            info['vulkan_package_sha256'] = VULKAN_SHA256
        build_info = (json.dumps(info, indent=2) + '\n').encode('utf-8')
        extras = {name: source.read('tools/sd_cpp/' + name).replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                  for name in LAUNCHERS}
        extras['test_cuda.py'] = source.read('tools/sd_cpp/portable_start.py')
        extras['Modellinstallation.txt'] = source.read('docs/model-installation.txt')
        vulkan_bytes = vulkan_addon(source, folder, args.vulkan) if args.vulkan else None
        app_files = [name for name in source.namelist() if not name.startswith(('models/', 'tests/', 'tools/', '.'))
                     and not name.endswith('/') and name not in ('Dockerfile', 'docker-compose.yml', 'entrypoint.sh')]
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
    checksums = [f'{hashlib.sha256(content).hexdigest()}  {name}' for name, content in sorted(assets.items())]
    assets.update({'BUILD-INFO.json': build_info, 'RELEASE-NOTES.md': notes,
                   'SHA256SUMS.txt': ('\n'.join(checksums) + '\n').encode('ascii')})
    write_assets(output, assets)
    print(f'Packaged Git revision {revision}')


if __name__ == '__main__':
    main()
