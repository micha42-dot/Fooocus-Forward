"""Build the local Windows update from this checkout: python -m tools.build_sync."""
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import fooocus_version
from modules import sd_cpp, sd_cpp_downloads as downloads
from tools import build_release


ROOT = build_release.ROOT
OUTPUT = ROOT / 'release/SDXL-Test/Fooocus-Forward-Komplett-Sync.zip'


def payload():
    patterns = ['modules/*.py', 'tools/*.py', 'tools/sd_cpp/*', 'docs/*.md', 'docs/*.html',
                'docs/model-installation.txt', 'css/*.css', 'javascript/*.js',
                'webui.py', 'launch.py', 'readme.md', 'fooocus_version.py']
    paths = set(build_release.git('ls-files', '--', *patterns).decode().splitlines())
    paths.add('tools/build_sync.py')
    files = {'Fooocus/' + name: (ROOT / name).read_bytes() for name in sorted(paths)}
    for name in build_release.LAUNCHERS:
        content = files['Fooocus/tools/sd_cpp/' + name]
        files[name] = content.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    for backend in ('cuda', 'vulkan'):
        files[f'test_{backend}.py'] = files['Fooocus/tools/sd_cpp/portable_start.py']
    files['Modellinstallation.txt'] = files['Fooocus/docs/model-installation.txt']
    version = fooocus_version.version
    files['INSTALL.txt'] = build_release.installation_notes(fooocus_version.product_name, version)
    files['RELEASE-NOTES.md'] = files[f'Fooocus/docs/release-{version.split()[0]}.md']

    def link(folder, filename, asset):
        files[f'Model Downloads/{folder}/{filename}.url'] = (
            f'[InternetShortcut]\r\nURL={asset.url}\r\n'.encode('utf-8'))

    for asset in downloads.ATOMICCHAT_ENCODERS.values():
        link('FLUX.3 Image Klein/AtomicChat', asset.filename, asset)
    for family, entries in downloads.CHECKPOINTS.items():
        for _, asset in entries:
            link(family, asset.filename, asset)
    for _, filename, asset in downloads.SD_REFERENCE_FILES:
        link('SD Edit References', filename, asset)
    for backend, assets in downloads.CATALOG.items():
        for asset in assets:
            link(backend.removesuffix(' (CPP)'), asset.filename, asset)
    link(sd_cpp.KREA_TURBO.removesuffix(' (CPP)'), downloads.KREA_VISION.filename, downloads.KREA_VISION)
    link('Fooocus Upscaler', downloads.FOOOCUS_UPSCALER.filename, downloads.FOOOCUS_UPSCALER)
    for entry in downloads.COMMUNITY:
        link('Community', entry.filename, entry.file)

    info = dict(product=fooocus_version.product_name, version=version, package='local sync',
                base_commit=build_release.git('rev-parse', 'HEAD').decode().strip(),
                cpp='999f489', files={n: hashlib.sha256(data).hexdigest() for n, data in files.items()})
    files['BUILD-INFO.json'] = (json.dumps(info, indent=2) + '\n').encode()
    return files


def main():
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    files = payload()
    for name in files:
        path = Path(name)
        if ('models' in path.parts or path.suffix.lower() not in
                {'.md', '.html', '.txt', '.py', '.patch', '.bat', '.css', '.js', '.url', '.json'}):
            raise ValueError(f'Unexpected sync file: {name}')
    if before:
        with ZipFile(OUTPUT) as old:
            missing = set(old.namelist()) - files.keys()
            if missing:
                raise ValueError(f'Review obsolete sync entries before replacing: {sorted(missing)}')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as temp:
        target = Path(temp) / OUTPUT.name
        with ZipFile(target, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        with ZipFile(target) as archive:
            if archive.testzip() or {n: archive.read(n) for n in archive.namelist()} != payload():
                raise ValueError('Archive differs from checkout.')
        if (OUTPUT.read_bytes() if OUTPUT.exists() else None) != before:
            raise RuntimeError('Another process updated the sync ZIP.')
        target.replace(OUTPUT)
    print(f'{OUTPUT}: {len(files)} verified entries')


if __name__ == '__main__':
    main()
