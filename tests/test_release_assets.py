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

    def test_runtime_constants_come_from_the_shared_helper(self):
        from modules import sd_cpp_helper
        from tools.sd_cpp import install_runtime

        self.assertEqual(install_runtime.VERSION, sd_cpp_helper.CPP_VERSION)
        self.assertEqual(install_runtime.COMMIT, sd_cpp_helper.CPP_COMMIT)
        self.assertEqual(install_runtime.runtime_folder('cuda'),
                         'cuda-' + sd_cpp_helper.CPP_VERSION)

    def test_optional_runtime_uses_separate_pins_and_preserves_installed_version(self):
        from modules import sd_cpp_helper
        from tools.sd_cpp import install_runtime as installer

        self.assertIn(installer.TEST_COMMIT.encode(), sd_cpp_helper.SUPPORTED_COMMITS)
        self.assertEqual(installer.TEST_VERSION, '1307')
        self.assertEqual(installer.TEST_COMMIT, '0a45f1e')
        self.assertNotEqual(installer.TEST_ASSETS, installer.ASSETS)
        with self.assertRaises(ValueError):
            installer.runtime_folder('cuda', 'invalid')
        for backend in ('cuda', 'vulkan'):
            archive = BytesIO()
            with ZipFile(archive, 'w') as bundle:
                for name in ('sd-cli.exe', f'ggml-{backend}.dll', 'stable-diffusion.cpp.txt',
                             'stable-diffusion.dll', 'sd-server.exe'):
                    bundle.writestr(name, b'test')
            data = archive.getvalue()
            digest = hashlib.sha256(data).hexdigest()
            with tempfile.TemporaryDirectory() as temp, patch.object(installer, 'urlopen') as fetch:
                root = Path(temp)
                default = root / installer.runtime_folder(backend)
                default.mkdir()
                (default / 'sd-cli.exe').write_bytes(b'keep')
                tag = installer.TEST_VERSION
                target = root / installer.runtime_folder(backend, tag)
                spec = installer.TEST_ASSETS[backend][0], len(data), digest
                with patch.dict(installer.TEST_ASSETS, {backend: spec}):
                    fetch.return_value = BytesIO(b'x' * len(data))
                    with self.assertRaisesRegex(ValueError, 'verification failed'):
                        installer.install_runtime(root, backend, tag)
                    self.assertFalse(target.exists())
                    fetch.return_value = BytesIO(data)
                    self.assertEqual(installer.install_runtime(root, backend, tag), target)
                    self.assertIn('master-1307-0a45f1e/' + installer.archive_name(backend, tag),
                                  fetch.call_args.args[0])
                    with self.assertRaisesRegex(ValueError, 'already exists'):
                        installer.install_runtime(root, backend, tag)
                self.assertEqual((default / 'sd-cli.exe').read_bytes(), b'keep')
                self.assertEqual((target / 'sd-cli.exe').read_bytes(), b'test')
                self.assertFalse((target / 'sd-server.exe').exists())

    def test_backend_launcher_marker_is_unambiguous(self):
        from tools.sd_cpp.install_runtime import launcher_for_backend

        source = b'set "BACKEND=cuda"\r\n'
        self.assertEqual(launcher_for_backend(source, 'vulkan'), b'set "BACKEND=vulkan"\r\n')
        for invalid in (b'', b'BACKEND=cuda\nBACKEND=cuda\n', b'BACKEND=cuda\nBACKEND=vulkan\n'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                launcher_for_backend(invalid, 'vulkan')

    def test_sync_has_crlf_bats_alias_and_no_internal_merge_list(self):
        from tools import build_sync

        files = build_sync.payload()
        self.assertIn('Start-CUDA.bat', files)
        self.assertEqual(files['Start-CUDA.bat'], files['Start-CPP.bat'])
        self.assertFalse(any(name.endswith('MERKLISTE.md') for name in files))
        for name, data in files.items():
            if name.endswith('.bat'):
                self.assertNotIn(b'\n', data.replace(b'\r\n', b''), name)

    def test_public_payload_rejects_model_files_even_in_subdirectories(self):
        from tools import build_release
        for ext in ('.GGUF', '.sft', '.part', '.safetensors', '.ckpt'):
            with self.subTest(ext=ext), ZipFile(BytesIO(), 'w') as archive:
                archive.writestr('models/nested/model' + ext, b'weight')
                with self.assertRaisesRegex(ValueError, 'model or partial'):
                    build_release.validate_payload(archive)

    def test_windows_empty_git_config_survives_environment_restore(self):
        from tools import build_release
        import os
        with patch.dict(os.environ, GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='test.empty', GIT_CONFIG_VALUE_0=''):
            self.assertEqual(build_release.git('config', '--get', 'test.empty').strip(), b'')

    def test_public_payload_rejects_internal_merge_list(self):
        from tools import build_release

        with ZipFile(BytesIO(), 'w') as archive:
            archive.writestr('MERKLISTE.md', b'internal')
            with self.assertRaisesRegex(ValueError, 'Local configuration'):
                build_release.validate_payload(archive)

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

    def test_release_sync_must_match_the_selected_commit_and_payload(self):
        from tools import build_release, build_sync

        manifest = b'{"version":"1.0", "base_commit":"abc"}'
        files = {'BUILD-INFO.json': manifest, 'Start-CPP.bat': b'original'}
        with tempfile.TemporaryDirectory() as temporary, patch.object(build_sync, 'payload', return_value=files), \
                patch.object(build_release, 'git', side_effect=lambda *args: b'abc' if args[0] == 'rev-parse' else b''):
            path = Path(temporary) / 'sync.zip'
            def write(entries):
                with ZipFile(path, 'w') as archive:
                    for name, content in entries.items():
                        archive.writestr(name, content)

            write(files)
            self.assertEqual(build_release.checked_sync(path, 'abc', '1.0'), path.read_bytes())
            with self.assertRaises(ValueError):
                build_release.checked_sync(path, 'other', '1.0')
            with self.assertRaises(ValueError):
                build_release.checked_sync(path, 'abc', '1.1')
            for mismatch in ({'Start-CPP.bat': b'mixed'}, {'private.txt': b'unexpected'}):
                write(files | mismatch)
                with self.assertRaises(ValueError):
                    build_release.checked_sync(path, 'abc', '1.0')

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
