"""Install the verified stable-diffusion.cpp 1265 runtime beside Forward."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

COMMIT = '7138cbe'
TAG = f'master-1265-{COMMIT}'
ASSETS = {
    'cuda': ('cuda12', 444002024, '7fd9dce30c7d56b148ab840c7555a91493ad0bacaf73e3c14c04b9a673207825'),
    'vulkan': ('vulkan', 32737141, 'd9201c468ebd4516540d4ba144aa06dd44c037b2cea5d19efd43a94e64596d9f'),
}


def archive_name(backend):
    return f'sd-master-{COMMIT}-bin-win-{ASSETS[backend][0]}-x64.zip'


def runtime_members(source, backend):
    """Keep the CLI, runtime libraries and all upstream license notices together."""
    members = {}
    for entry in source.infolist():
        name = entry.filename
        if not any(c in name for c in ('/', '\\', ':')) and (
                name == 'sd-cli.exe' or name.endswith(('.dll', '.txt'))):
            if name in members:
                raise ValueError(f'Duplicate runtime archive entry: {name}')
            members[name] = entry
    required = {'sd-cli.exe', 'stable-diffusion.dll', f'ggml-{backend}.dll', 'stable-diffusion.cpp.txt'}
    if not required <= members.keys():
        raise ValueError('Incomplete CPP runtime.')
    return members


def install_runtime(root, backend):
    _, expected_size, expected_hash = ASSETS[backend]
    target = root / (backend + '-1265')
    if target.exists() or target.is_symlink():
        raise ValueError(f'{target} already exists. Move it out of the installation before reinstalling.')
    url = f'https://github.com/leejet/stable-diffusion.cpp/releases/download/{TAG}/{archive_name(backend)}'
    print(f'Downloading {TAG} for {backend} ({expected_size / 10**6:.0f} MB)', flush=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        work = Path(work)
        archive = work / 'runtime.zip'
        stage = work / 'runtime'
        stage.mkdir()
        size = 0
        digest = hashlib.sha256()
        with urlopen(url, timeout=60) as stream, archive.open('wb') as output:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > expected_size:
                    raise ValueError('Unexpected CPP runtime size.')
                digest.update(chunk)
                output.write(chunk)
        if size != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError('CPP runtime verification failed.')
        with ZipFile(archive) as source:
            members = runtime_members(source, backend)
            for filename, entry in members.items():
                with source.open(entry) as src, (stage / filename).open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
        stage.rename(target)
    return target
