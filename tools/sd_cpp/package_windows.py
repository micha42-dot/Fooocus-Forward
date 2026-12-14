"""Build a Windows CPP runtime for CUDA (default) or the separate Vulkan package."""

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
# Approved master-1243-999f489 binary archives and the subdirectory to copy.
SOURCES = {
    'cuda': {
        '5cf9a38866e62bd79c3d0b689b0c778b7aae2781a159b1c4f5c3bca697f4f918': '',
        'bf7bf13990380f3c92289b37deb0bf2281609ad7a1ff5d404c89e6a3fbdc2a53': 'cuda/',
    },
    'vulkan': {
        '99bd2be11526ea4f9d733af20c65ce0ce0ad02dc2aa0786a4bd323f26562257d': 'SDXL-Test/vulkan/',
    },
}
INPAINT_SHA256 = '41603205e7bd1e53f393ca72045b0cd5d86dce72bdce986a9bc919c4f14184eb'


def launchers(backend='cuda'):
    if backend not in SOURCES:
        raise ValueError('Unknown CPP backend.')
    bat = (HERE / 'Start-CPP.bat').read_text(encoding='ascii')
    bat = bat.replace('BACKEND=cuda', 'BACKEND=' + backend).replace('\n', '\r\n').encode('ascii')
    files = {f'test_{backend}.py': (HERE / 'portable_start.py').read_bytes()}
    if backend == 'cuda':
        files['Start-CPP.bat'] = files['Start-CUDA.bat'] = bat
        batch = (HERE / 'Start-CPP-Batch.bat').read_text(encoding='ascii')
        files['Start-CPP-Batch.bat'] = batch.replace('\n', '\r\n').encode('ascii')
    else:
        files['Start-Vulkan.bat'] = bat
    return files


def build(source, output, backend='cuda', inpaint=None):
    files = launchers(backend)
    if inpaint:
        if backend != 'vulkan':
            raise ValueError('This inpaint companion is only packaged for Vulkan.')
        with ZipFile(inpaint) as package:
            companion = package.read('vulkan/fooocus-cli.exe')
        if hashlib.sha256(companion).hexdigest() != INPAINT_SHA256:
            raise ValueError('Unexpected Fooocus inpaint companion.')
        files['vulkan/fooocus-cli.exe'] = companion
    with source.open('rb') as raw, ExitStack() as cleanup:
        digest = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1024 * 1024), b''):
            digest.update(chunk)
        prefix = SOURCES[backend].get(digest.hexdigest())
        if prefix is None:
            raise ValueError(f'Unexpected SHA-256 for the {backend} archive.')
        with ZipFile(raw) as upstream, output.open('xb') as stream:
            cleanup.callback(output.unlink)
            members = {}
            for entry in upstream.infolist():
                if not entry.filename.startswith(prefix):
                    continue
                name = entry.filename[len(prefix):]
                if '/' not in name and '\\' not in name and (name == 'sd-cli.exe' or name.endswith(('.dll', '.txt'))):
                    members[name] = entry
            if not {'sd-cli.exe', f'ggml-{backend}.dll', 'stable-diffusion.cpp.txt'} <= members.keys():
                raise ValueError('Incomplete CPP archive.')
            with ZipFile(stream, 'w', ZIP_DEFLATED, compresslevel=6) as result:
                for name, data in files.items():
                    result.writestr(name, data)
                for name, entry in members.items():
                    with upstream.open(entry) as src, result.open(f'{backend}/{name}', 'w') as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
        with ZipFile(output) as result:
            if result.testzip() is not None:
                raise ValueError('CPP package verification failed.')
        cleanup.pop_all()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--backend', choices=SOURCES, default='cuda')
    parser.add_argument('--inpaint', type=Path, help='Optional SDXL-Test-Fooocus-Inpaint-CPP.zip for Vulkan.')
    build(**vars(parser.parse_args()))
