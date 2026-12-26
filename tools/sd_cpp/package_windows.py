"""Build a Windows CPP runtime for CUDA (default) or the separate Vulkan package."""

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
if __package__:
    from .install_runtime import ASSETS, VERSION, launcher_for_backend, release, runtime_folder, runtime_members
else:
    from install_runtime import ASSETS, VERSION, launcher_for_backend, release, runtime_folder, runtime_members

INPAINT_SHA256 = '41603205e7bd1e53f393ca72045b0cd5d86dce72bdce986a9bc919c4f14184eb'
LAUNCHER_ALIASES = {'Start-CUDA.bat': 'Start-CPP.bat'}


def launchers(backend='cuda'):
    bat = (HERE / 'Start-CPP.bat').read_text(encoding='ascii')
    bat = launcher_for_backend(bat, backend).replace('\n', '\r\n').encode('ascii')
    files = {f'test_{backend}.py': (HERE / 'portable_start.py').read_bytes()}
    if backend == 'cuda':
        files['Start-CPP.bat'] = bat
        for alias, source in LAUNCHER_ALIASES.items():
            files[alias] = files[source]
        files['Start-CPP-Legacy.bat'] = (HERE / 'Start-CPP-Legacy.bat').read_text('ascii').replace('\n', '\r\n').encode('ascii')
    else:
        files['Start-Vulkan.bat'] = bat
    return files


def add_runtime(result, folder, source, backend, inpaint=None, version=VERSION):
    """Use the same pinned upstream archive for release, local sync and standalone packages."""
    _, assets = release(version)
    prefix = f'{folder}{runtime_folder(backend, version)}/'
    if inpaint:
        if backend != 'vulkan':
            raise ValueError('This inpaint companion is only packaged for Vulkan.')
        with ZipFile(inpaint) as package:
            companion = package.read('vulkan/fooocus-cli.exe')
        if hashlib.sha256(companion).hexdigest() != INPAINT_SHA256:
            raise ValueError('Unexpected Fooocus inpaint companion.')
        result.writestr(prefix + 'fooocus-cli.exe', companion)
    with source.open('rb') as raw:
        digest = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != assets[backend][2]:
            raise ValueError(f'Unexpected SHA-256 for the {backend} archive.')
        raw.seek(0)
        with ZipFile(raw) as upstream:
            for name, entry in runtime_members(upstream, backend).items():
                with upstream.open(entry) as src, result.open(prefix + name, 'w') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


def build(source, output, backend='cuda', inpaint=None):
    files = launchers(backend)
    with ExitStack() as cleanup:
        with output.open('xb') as stream:
            cleanup.callback(output.unlink)
            with ZipFile(stream, 'w', ZIP_DEFLATED, compresslevel=6) as result:
                for name, data in files.items():
                    result.writestr(name, data)
                add_runtime(result, '', source, backend, inpaint)
        with ZipFile(output) as result:
            if result.testzip() is not None:
                raise ValueError('CPP package verification failed.')
        cleanup.pop_all()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--backend', choices=ASSETS, default='cuda')
    parser.add_argument('--inpaint', type=Path, help='Optional SDXL-Test-Fooocus-Inpaint-CPP.zip for Vulkan.')
    build(**vars(parser.parse_args()))
