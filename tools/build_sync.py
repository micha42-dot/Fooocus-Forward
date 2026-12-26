"""Build the local Windows update from this checkout: python -m tools.build_sync."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import fooocus_version
from modules import sd_cpp, sd_cpp_downloads as downloads
from tools import build_release
from tools.sd_cpp.install_runtime import (VERSION, TEST_VERSION, TEST_COMMIT, archive_name, launcher_for_backend,
                                          runtime_folder, runtime_members)


ROOT = build_release.ROOT
OUTPUT = ROOT / 'release/SDXL-Test/Fooocus-Forward-Komplett-Sync.zip'


def payload():
    """Return expected bytes; repeated reads in callers are integrity checks."""
    patterns = ['modules/*.py', 'tools/*.py', 'tools/sd_cpp/*', 'docs/*.md', 'docs/*.html',
                'docs/model-installation.txt', 'css/*.css', 'javascript/*.js',
                'extras/expansion.py', 'extras/inpaint_mask.py', 'requirements_versions.txt',
                'extras/facexlib/utils/face_utils.py', 'experiments_expansion.py', 'docker.md',
                'webui.py', 'launch.py', 'build_launcher.py', 'ldm_patched/unipc/uni_pc.py',
                'readme.md', 'fooocus_version.py']
    paths = set(build_release.git('ls-files', '--', *patterns).decode().splitlines())
    paths.add('tools/build_sync.py')
    # Include newly added workflows and the installer before they are committed.
    for name in ('modules/model_signature.py', 'modules/sd_cpp_finish.py', 'modules/sd_cpp_control.py', 'modules/sd_cpp_workflows.py', 'modules/krea_identity.dgl',
                 'modules/seedvr2_image.dgl', 'docs/cpp-workflow-license.txt', 'tools/sd_cpp/install_runtime.py'):
        if (ROOT / name).is_file():
            paths.add(name)
    files = {'Fooocus/' + name: (ROOT / name).read_bytes() for name in sorted(paths)}
    for name in build_release.LAUNCHERS:
        files[name] = files['Fooocus/tools/sd_cpp/' + name]
    for alias, source_name in build_release.LAUNCHER_ALIASES.items():
        files[alias] = files[source_name]
    # Normalize every shipped BAT, including the copies below Fooocus/tools.
    # This keeps sync packages independent of the cloning machine's autocrlf.
    for name, content in list(files.items()):
        if name.endswith('.bat'):
            files[name] = content.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    files['Start-Vulkan.bat'] = launcher_for_backend(files['Start-CPP.bat'], 'vulkan')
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
    for filename, asset in downloads.CONTROL_FILES.values():
        link('ControlNet', filename, asset)
    for asset in downloads.SEEDVR_FILES:
        link('SeedVR2 Restore', asset.filename, asset)
    for entry in downloads.COMMUNITY:
        link('Community', entry.filename, entry.file)

    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    sync_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    info = dict(product=fooocus_version.product_name, version=version, package='local sync',
                base_commit=build_release.git('rev-parse', 'HEAD').decode().strip(),
                sync_id=sync_id, cpp=build_release.COMMIT, cpp_test=TEST_COMMIT, files=hashes)
    files['BUILD-INFO.json'] = (json.dumps(info, indent=2) + '\n').encode()
    return files


def bundle_runtime(backend, files, version=VERSION):
    """Build a single offline upgrade alongside the small, code-only sync."""
    runtime = OUTPUT.parent / archive_name(backend, version)
    companion = build_release.INPAINT_ARCHIVE if backend == 'vulkan' else None
    target = OUTPUT.with_name(f'Fooocus-Forward-CPP-{version}-{backend.upper()}-Sync.zip')
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as temp:
        stage = Path(temp) / target.name
        with ZipFile(stage, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, data in files.items():
                archive.writestr(name, data)
            build_release.add_runtime(archive, '', runtime, backend, companion, version)
        with ZipFile(stage) as archive, ZipFile(runtime) as upstream:
            expected = {f'{runtime_folder(backend, version)}/{name}': entry for name, entry in
                        runtime_members(upstream, backend).items()}
            extra = {f'{runtime_folder("vulkan", version)}/fooocus-cli.exe'} if companion else set()
            if (set(archive.namelist()) != files.keys() | expected.keys() | extra
                    or any(archive.read(k) != v for k, v in payload().items())):
                raise ValueError('Bundled sync differs from checkout.')
            for name, entry in expected.items():
                with archive.open(name) as a, upstream.open(entry) as b:
                    while True:
                        block = a.read(1024 * 1024)
                        if block != b.read(1024 * 1024):
                            raise ValueError(f'Unexpected runtime contents: {name}')
                        if not block:
                            break
            if companion:
                with ZipFile(companion) as original:
                    if archive.read(f'{runtime_folder("vulkan", version)}/fooocus-cli.exe') != original.read('vulkan/fooocus-cli.exe'):
                        raise ValueError('Inpaint companion differs from the original.')
        stage.replace(target)
    print(f'{target}: verified code and {backend} runtime')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', action='append', choices=('cuda', 'vulkan'),
                        help='Also build an offline update for this backend.')
    parser.add_argument('--test-runtime', action='append', choices=('cuda', 'vulkan'),
                        help=f'Bundle the optional side-by-side CPP {TEST_VERSION} test runtime.')
    args = parser.parse_args()
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    files = payload()
    for name in files:
        path = Path(name)
        if ('models' in path.parts or path.suffix.lower() not in
                {'.md', '.dgl', '.html', '.txt', '.py', '.patch', '.bat', '.css', '.js', '.url', '.json'}):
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
    sync_id = json.loads(files['BUILD-INFO.json'])['sync_id']
    print(f'{OUTPUT}: {len(files)} verified entries (sync {sync_id})')
    for backend in args.runtime or ():
        bundle_runtime(backend, files)
    for backend in args.test_runtime or ():
        bundle_runtime(backend, files, TEST_VERSION)


if __name__ == '__main__':
    main()
