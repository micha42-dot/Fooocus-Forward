import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools.build_release import write_assets
from tools.sd_cpp import package_windows


class TestReleaseAssets(unittest.TestCase):
    def test_cpp_packages_have_disjoint_starters_and_runtimes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packaged = {}
            for backend in ('cuda', 'vulkan'):
                source = root / (backend + '-source.zip')
                target = root / (backend + '.zip')
                with ZipFile(source, 'w') as archive:
                    for name in ('sd-cli.exe', 'stable-diffusion.dll', 'stable-diffusion.cpp.txt', f'ggml-{backend}.dll',
                                 'models/ignored.txt', 'sd-server.exe', 'Fooocus/launch.py'):
                        archive.writestr(name, b'file')
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                options = {} if backend == 'cuda' else {'backend': backend}
                with self.assertRaises(ValueError):
                    package_windows.build(source, target, **options)
                self.assertFalse(target.exists())
                with patch.dict(package_windows.ASSETS, {backend: (backend, source.stat().st_size, digest)}):
                    package_windows.build(source, target, **options)
                    with self.assertRaises(FileExistsError):
                        package_windows.build(source, target, **options)
                with ZipFile(target) as result:
                    packaged[backend] = set(result.namelist())
                    names = ['Start-CPP.bat', 'Start-CUDA.bat'] if backend == 'cuda' else ['Start-Vulkan.bat']
                    extra = {'Start-CPP-Legacy.bat'} if backend == 'cuda' else set()
                    self.assertEqual(packaged[backend], {*names, *extra, f'test_{backend}.py', f'{backend}-1265/sd-cli.exe',
                                                         f'{backend}-1265/stable-diffusion.dll',
                                                         f'{backend}-1265/ggml-{backend}.dll',
                                                         f'{backend}-1265/stable-diffusion.cpp.txt'})
                    for name in names:
                        self.assertIn(f'BACKEND={backend}"\r\n'.encode(), result.read(name))
            self.assertTrue(packaged['cuda'].isdisjoint(packaged['vulkan']))

    def test_forward_release_pins_runtime_and_ignores_old_starters(self):
        from tools import build_release
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'pinned.zip'
            files = {'sd-cli.exe', 'ggml-cuda.dll', 'stable-diffusion.dll', 'stable-diffusion.cpp.txt', 'ggml.txt'}
            with ZipFile(source, 'w') as archive:
                for name in files | {'Start-CUDA.bat', 'test_cuda.py', 'cuda/other.exe'}:
                    archive.writestr(name, b'file')
            with ZipFile(Path(temporary) / 'out.zip', 'w') as archive:
                with self.assertRaises(ValueError):
                    build_release.add_cuda(archive, '', source)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                with patch.dict(build_release.ASSETS, {'cuda': ('cuda12', source.stat().st_size, digest)}):
                    build_release.add_cuda(archive, '', source)
                self.assertEqual(set(archive.namelist()), {'cuda-1265/' + name for name in files})
            self.assertEqual(set(build_release.LAUNCHERS), {'Start-CPP.bat', 'Start-CPP-Legacy.bat'})

    def test_release_checks_pins_and_launcher_before_packaging(self):
        from tools import build_release as builder

        installer = 'tools/sd_cpp/install_runtime.py'
        launcher = 'tools/sd_cpp/portable_start.py'
        helper = 'modules/sd_cpp_helper.py'
        files = {path: (builder.ROOT / path).read_bytes() for path in (installer, launcher, helper)}

        def check(entries):
            with ZipFile(BytesIO(), 'w') as archive:
                for path, data in entries.items():
                    archive.writestr(path, data)
                builder.validate_runtime(archive)

        # A compatible older revision can differ. Archived Python must never be executed.
        check({name: data + b'\nraise AssertionError()\n' for name, data in files.items()})
        for case, changes in (
            ('pre-1265 revision', {installer: None}),
            ('commit', {installer: files[installer].replace(builder.COMMIT.encode(), b'old')}),
            ('asset digest', {installer: files[installer].replace(builder.ASSETS['cuda'][2].encode(), b'old')}),
            ('launcher', {launcher: b"runtime = mode\n# '-1265' '7138cbe'"}),
            ('helper', {helper: b"allowed = (b'999f489',)"}),
        ):
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'matching checkout'):
                check({path: data for path, data in (files | changes).items() if data is not None})

    def test_conflict_preserves_existing_release_and_allows_retry(self):
        assets = {'source.zip': b'source', 'windows.zip': b'windows', 'RELEASE-NOTES.md': b'notes',
                  'BUILD-INFO.json': b'new info'}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            info = folder / 'BUILD-INFO.json'
            info.write_bytes(b'previous info')
            notes = folder / 'RELEASE-NOTES.md'
            notes.write_bytes(b'notes')
            with self.assertRaises(FileExistsError):
                write_assets(folder, assets)
            self.assertEqual({info, notes}, set(folder.iterdir()))
            self.assertEqual(info.read_bytes(), b'previous info')
            info.unlink()
            write_assets(folder, assets)
            self.assertEqual(assets, {file.name: file.read_bytes() for file in folder.iterdir()})
