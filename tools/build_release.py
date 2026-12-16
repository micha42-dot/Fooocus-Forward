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
LAUNCHERS = ('Start-CPP.bat', 'Start-CPP-Legacy.bat')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def installation_notes(product, version):
    text = rf"""{product} {version} - Windows x64, CUDA 12

Close Fooocus and extract to a separate directory. Keep both Start-CPP files,
test_cuda.py, cuda and Fooocus together. Reuse an existing compatible Fooocus
python_embeded directory here or one directory above the launchers.
This package contains no Python installation, model directory or model weights.

Point Modellordner.txt next to Start-CPP.bat at your existing absolute models
folder, or use Fooocus\models. Install a local SDXL or SD 1.5 checkpoint in
checkpoints, or follow Fooocus\docs\local-backends.md for the three FLUX.2
Klein 4B or Z-Image Turbo files. Each needs its matching VAE.

Start-CPP.bat --check tests CUDA discovery. Start-CPP.bat opens the UI.
Start-CPP-Legacy.bat disables experimental SDXL speed options. Select the
model family under Advanced > Models > Generation backend. Outputs are saved
under Fooocus\outputs. Refresh the browser after updating.
"""
    return text.replace('\n', '\r\n').encode('ascii')


def add_cuda(windows, folder, archive):
    with archive.open('rb') as raw:
        digest = hashlib.sha256()
        for block in iter(lambda: raw.read(1024 * 1024), b''):
            digest.update(block)
        if digest.hexdigest() != CUDA_SHA256:
            raise ValueError('Wrong CUDA runtime archive for 999f489.')
        raw.seek(0)
        with ZipFile(raw) as cuda:
            files = [n for n in cuda.namelist() if n.startswith('cuda/') and n.count('/') == 1
                     and (n == 'cuda/sd-cli.exe' or n.endswith(('.dll', '.txt')))]
            required = {'cuda/sd-cli.exe', 'cuda/ggml-cuda.dll', 'cuda/stable-diffusion.dll',
                        'cuda/stable-diffusion.cpp.txt'}
            if not required.issubset(files):
                raise ValueError('Incomplete CUDA archive.')
            for name in files:
                with cuda.open(name) as src, windows.open(folder + name, 'w') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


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
        build_info = (json.dumps(info, indent=2) + '\n').encode('utf-8')
        extras = {name: source.read('tools/sd_cpp/' + name).replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                  for name in LAUNCHERS}
        extras['test_cuda.py'] = source.read('tools/sd_cpp/portable_start.py')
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
    checksums = [f'{hashlib.sha256(content).hexdigest()}  {name}' for name, content in sorted(assets.items())]
    assets.update({'BUILD-INFO.json': build_info, 'RELEASE-NOTES.md': notes,
                   'SHA256SUMS.txt': ('\n'.join(checksums) + '\n').encode('ascii')})
    write_assets(output, assets)
    print(f'Packaged Git revision {revision}')


if __name__ == '__main__':
    main()
