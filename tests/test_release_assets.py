import hashlib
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
            for backend, prefix in [('cuda', ''), ('vulkan', 'SDXL-Test/vulkan/')]:
                source = root / (backend + '-source.zip')
                target = root / (backend + '.zip')
                with ZipFile(source, 'w') as archive:
                    for name in ('sd-cli.exe', 'stable-diffusion.cpp.txt', f'ggml-{backend}.dll',
                                 'models/ignored.txt', 'sd-server.exe', 'Fooocus/launch.py'):
                        archive.writestr(prefix + name, b'file')
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                options = {} if backend == 'cuda' else {'backend': backend}
                with self.assertRaises(ValueError):
                    package_windows.build(source, target, **options)
                self.assertFalse(target.exists())
                with patch.dict(package_windows.SOURCES[backend], {digest: prefix}):
                    package_windows.build(source, target, **options)
                    with self.assertRaises(FileExistsError):
                        package_windows.build(source, target, **options)
                with ZipFile(target) as result:
                    packaged[backend] = set(result.namelist())
                    names = ['Start-CPP.bat', 'Start-CUDA.bat'] if backend == 'cuda' else ['Start-Vulkan.bat']
                    extra = {'Start-CPP-Legacy.bat'} if backend == 'cuda' else set()
                    self.assertEqual(packaged[backend], {*names, *extra, f'test_{backend}.py', f'{backend}/sd-cli.exe',
                                                         f'{backend}/ggml-{backend}.dll',
                                                         f'{backend}/stable-diffusion.cpp.txt'})
                    for name in names:
                        self.assertIn(f'BACKEND={backend}"\r\n'.encode(), result.read(name))
            self.assertTrue(packaged['cuda'].isdisjoint(packaged['vulkan']))

    def test_forward_release_pins_runtime_and_ignores_old_starters(self):
        from tools import build_release
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'pinned.zip'
            files = {'cuda/sd-cli.exe', 'cuda/ggml-cuda.dll', 'cuda/stable-diffusion.dll',
                     'cuda/stable-diffusion.cpp.txt'}
            with ZipFile(source, 'w') as archive:
                for name in files | {'Start-CUDA.bat', 'test_cuda.py', 'cuda/other.exe'}:
                    archive.writestr(name, b'file')
            with ZipFile(Path(temporary) / 'out.zip', 'w') as archive:
                with self.assertRaises(ValueError):
                    build_release.add_cuda(archive, '', source)
                with patch.object(build_release, 'CUDA_SHA256', hashlib.sha256(source.read_bytes()).hexdigest()):
                    build_release.add_cuda(archive, '', source)
                self.assertEqual(set(archive.namelist()), files)
            self.assertEqual(set(build_release.LAUNCHERS), {'Start-CPP.bat', 'Start-CPP-Legacy.bat'})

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
