"""Acquire only the audited Fooocus Advanced runtime, never an arbitrary branch."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

PIN = '5ba643c835a4aa7ce8759c275081d812bfd47e6c'
URL = f'https://codeload.github.com/micha42-dot/Fooocus_Advanced/zip/{PIN}'
DIGEST = '33016eb26356d8264d51da36e52a7206112607e798160a5379ceee7b7dbf76bd'
LIMIT = 20 * 1024**2
ROOTS = ('modules', 'ldm_patched', 'extras', 'sdxl_styles')
FILES = ('LICENSE', 'args_manager.py', 'fooocus_version.py', 'shared.py', 'presets/default.json')


def selected(name):
    if '__pycache__' in name.split('/') or name.endswith(('.pyc', '.pyo')):
        return False
    return (name in FILES or name.startswith(('ldm_patched/', 'modules/', 'extras/'))
            or name.startswith('sdxl_styles/') and name.endswith('.json'))


def verify(files):
    # Commit to both file names and contents, allowing Windows Git line endings.
    digest = sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b'\0' + sha256(data.replace(b'\r\n', b'\n')).digest())
    if digest.hexdigest() != DIGEST:
        raise ValueError('Fooocus Advanced source mismatch. Expected 0.9.4 at ' + PIN[:7])
    return files


def unpack(data):
    with ZipFile(BytesIO(data)) as archive:
        items = archive.infolist()
        if len(items) > 2000 or sum(f.file_size for f in items) > LIMIT:
            raise ValueError('Unexpected Advanced archive size')
        files = {}
        for item in items:
            name = item.filename.partition('/')[2]
            if not item.is_dir() and selected(name):
                if name in files:
                    raise ValueError('Duplicate Advanced archive member')
                files[name] = archive.read(item)
        return verify(files)


def cache_dir():
    return Path('cache').resolve() / 'classic'


def sources(cache, local, *, download=False):
    if local:
        path = Path(local).expanduser().resolve(strict=True)
        names = list(FILES)
        for folder in ROOTS:
            names.extend(p.relative_to(path).as_posix() for p in (path / folder).rglob('*') if p.is_file())
        return verify({n: (path / n).read_bytes() for n in names if selected(n)})
    archive = cache / f'advanced-{PIN}.zip'
    if archive.is_file():
        try:
            with archive.open('rb') as f:
                data = f.read(LIMIT + 1)
            if len(data) > LIMIT:
                raise ValueError('Advanced archive exceeds size limit')
            return unpack(data)
        except (BadZipFile, ValueError, OSError) as exc:
            if not download:
                raise ValueError('Legacy cache needs repair. Reinstall it under Advanced.') from exc
    if not download:
        raise ValueError('Install Fooocus Advanced Legacy under Advanced before selecting it.')
    print(f'[Classic] Downloading Fooocus Advanced {PIN[:7]} from GitHub.', flush=True)
    with urlopen(URL, timeout=30) as f:
        data = f.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError('Advanced archive exceeds size limit')
    try:
        files = unpack(data)
    except BadZipFile as exc:
        raise ValueError('Invalid Advanced source archive') from exc
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        candidate = Path(tmp) / 'source.zip'
        candidate.write_bytes(data)
        os.replace(candidate, archive)
    return files


def install(target, cache, local=None):
    # Never import from a mutable checkout, or mix its modules with Forward.
    for name, data in sources(cache, local).items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
