"""Install a verified stable-diffusion.cpp runtime beside Forward."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

# Literal fallback pins let the release builder verify an archive without
# executing it. When the shared helper is available, its constants win.
VERSION = '1265'
COMMIT = '7138cbe'
TEST_VERSION = '1307'
TEST_COMMIT = '0a45f1e'
try:
    from modules.sd_cpp_helper import CPP_COMMIT as _SHARED_COMMIT, CPP_VERSION as _SHARED_VERSION
    from modules.sd_cpp_helper import TEST_COMMIT, TEST_VERSION
    VERSION = _SHARED_VERSION
    COMMIT = _SHARED_COMMIT
except ImportError:
    pass
TAG = f'master-{VERSION}-{COMMIT}'
ASSETS = {
    'cuda': ('cuda12', 444002024, '7fd9dce30c7d56b148ab840c7555a91493ad0bacaf73e3c14c04b9a673207825'),
    'vulkan': ('vulkan', 32737141, 'd9201c468ebd4516540d4ba144aa06dd44c037b2cea5d19efd43a94e64596d9f'),
}


TEST_ASSETS = {
    'cuda': ('cuda12', 450331959, 'b5af0f0f6ef5e758646ff217bada1ac2a922890c9ffab1871120efcd1a9f51c7'),
    'vulkan': ('vulkan', 32977078, 'c5243240d92027d2b59e835e8e863d83bfad5494b2ba551707189767ef56b8f8'),
}


def release(version):
    if version == VERSION:
        return COMMIT, ASSETS
    if version == TEST_VERSION:
        return TEST_COMMIT, TEST_ASSETS
    raise ValueError('Unknown CPP release.')


def runtime_folder(backend, version=VERSION):
    release(version)
    if backend not in ASSETS:
        raise ValueError('Unknown CPP backend.')
    return f'{backend}-{version}'


def launcher_for_backend(content, backend):
    """Replace one unambiguous CUDA marker, preserving str/bytes input."""
    if backend not in ASSETS:
        raise ValueError('Unknown CPP backend.')
    marker = 'BACKEND=cuda' if isinstance(content, str) else b'BACKEND=cuda'
    replacement = f'BACKEND={backend}' if isinstance(content, str) else f'BACKEND={backend}'.encode('ascii')
    if content.count(marker) != 1:
        raise ValueError('Expected exactly one BACKEND=cuda marker in the launcher.')
    if backend != 'cuda' and replacement in content:
        raise ValueError('Launcher already contains the target backend marker.')
    return content.replace(marker, replacement)


def archive_name(backend, version=VERSION):
    commit, assets = release(version)
    return f'sd-master-{commit}-bin-win-{assets[backend][0]}-x64.zip'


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


def install_runtime(root, backend, version=VERSION):
    commit, assets = release(version)
    tag = f'master-{version}-{commit}'
    target = root / runtime_folder(backend, version)
    _, expected_size, expected_hash = assets[backend]
    if target.exists() or target.is_symlink():
        raise ValueError(f'{target} already exists. Move it out of the installation before reinstalling.')
    url = f'https://github.com/leejet/stable-diffusion.cpp/releases/download/{tag}/{archive_name(backend, version)}'
    print(f'Downloading {tag} for {backend} ({expected_size / 10**6:.0f} MB)', flush=True)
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
