"""The portable launcher must select and label alternate runtimes explicitly."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TestPortableRuntime(unittest.TestCase):
    """Runs the real launcher script with a mocked torch and sd-cli probe.

    torch is only mocked inside the child process, so this module stays
    runnable on machines without an NVIDIA GPU or PyTorch.
    """

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='portable runtime ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project = Path(__file__).resolve().parents[1]
        (self.root / 'test_cuda.py').write_bytes(
            (self.project / 'tools/sd_cpp/portable_start.py').read_bytes())
        app = self.root / 'Fooocus'
        (app / 'models/checkpoints').mkdir(parents=True)
        (app / 'launch.py').write_text('raise AssertionError("unexpected UI launch")')
        for folder in ('cuda', 'cuda-1247'):
            runtime = self.root / folder
            runtime.mkdir()
            (runtime / 'sd-cli.exe').touch()
            (runtime / 'ggml-cuda.dll').touch()
        self.lib = self.root / 'python_embeded/Lib/site-packages/torch/lib'
        self.lib.mkdir(parents=True)
        for dll in ('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'):
            (self.lib / dll).touch()

    def script(self):
        return f"""
import sys, runpy, subprocess
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, {str(self.project)!r})
sys.argv = ['test_cuda.py']
lib = Path({str(self.lib)!r})
torch = sys.modules['torch'] = Mock()
torch.__file__ = str(lib.parent / '__init__.py')
torch.cuda.is_available.return_value = True
torch.cuda.get_device_name.return_value = 'RTX 4060'
torch.cuda.device_count.return_value = 1
torch.cuda.get_device_capability.return_value = (8, 9)
sys.modules['launch'] = sys.modules['__main__']
def probe(command, **kwargs):
    return subprocess.CompletedProcess(command, 0, 'CUDA0\\tRTX 4060\\nCPU\\ttest', '')
subprocess.run = probe
runpy.run_path('test_cuda.py')
assert Path(sys.argv[sys.argv.index('--sd-cpp')+1]) == Path({str(self.root)!r}).resolve() / 'cuda-1247' / 'sd-cli.exe'
label = sys.argv[sys.argv.index('--performance-run-label')+1]
assert label == 'cuda-mmap-cuda-1247', label
"""

    def start(self, runtime, graphs='', speed=''):
        env = dict(os.environ, FOOOCUS_CPP_RUNTIME=runtime, FOOOCUS_CPP_GRAPHS=graphs,
                   FOOOCUS_CPP_SPEED=speed)
        return subprocess.run([sys.executable, '-c', self.script()], cwd=self.root,
                              capture_output=True, text=True, env=env)

    def test_reference_downloads_use_persistent_folders(self):
        import json
        for custom in (False, True):
            root = self.root / ('custom' if custom else 'Fooocus/models')
            if custom:
                root.mkdir()
                (self.root / 'Modellordner.txt').write_text(str(root), encoding='utf-8')
            result = self.start('cuda-1247')
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((self.root / 'Test-Konfiguration-CUDA.txt').read_text())
            for name in ('controlnet', 'clip_vision', 'upscale_models'):
                self.assertEqual(Path(data['path_' + name]), root / name)
                self.assertTrue((root / name).is_dir())

    def test_shared_library_takes_priority_over_host_config_and_reads_it_once(self):
        import json
        root = self.root / 'primary'
        root.mkdir()
        second = self.root / 'secondary'
        (second / 'checkpoints').mkdir(parents=True)
        (self.root / 'Modellordner.txt').write_text(f'{root}\n{second}', encoding='utf-8')
        host = self.root / 'host models'
        settings = {}
        for folder in ('controlnet', 'clip_vision', 'upscale_models', 'vae', 'loras'):
            (host / folder).mkdir(parents=True)
            settings['path_' + folder] = str(host / folder)
        host_config = self.root / 'Fooocus/config.txt'
        host_config.write_text(json.dumps(settings), encoding='utf-8-sig')
        (host / 'clip_vision/clip_vision_vit_h.safetensors').touch()
        script = self.script().replace("runpy.run_path('test_cuda.py')", """
import os
from collections import Counter
reads = Counter()
launcher_root = Path.cwd().resolve()
original = Path.read_text
def read_text(path, *args, **kwargs):
    if path.name == 'config.txt':
        reads[path] += 1
    return original(path, *args, **kwargs)
Path.read_text = read_text
runpy.run_path('test_cuda.py')
assert reads and max(reads.values()) == 1, reads
legacy = os.environ['FOOOCUS_CPP_LEGACY_ASSETS'].split(os.pathsep)
for folder in ('controlnet', 'clip_vision', 'upscale_models'):
    assert str(launcher_root / 'host models' / folder) in legacy, legacy
""")
        env = dict(os.environ, FOOOCUS_CPP_RUNTIME='cuda-1247', FOOOCUS_CPP_GRAPHS='', FOOOCUS_CPP_SPEED='')
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=self.root,
                                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = self.root / 'Test-Konfiguration-CUDA.txt'
        data = json.loads(config.read_text())
        self.assertEqual(data['path_checkpoints'], [str(root / 'checkpoints'), str(second / 'checkpoints')])
        self.assertEqual(data['path_loras'][:2], [str(root / 'loras'), str(host / 'loras')])
        self.assertEqual(data['path_z_image_vae'][:2], [str(root / 'vae'), str(host / 'vae')])
        for name in ('controlnet', 'clip_vision', 'upscale_models', 'vae'):
            self.assertEqual(Path(data['path_' + name]), root / name)
            self.assertTrue((root / name).is_dir())
        (self.root / 'LoRA-Ordner.txt').write_text(str(host / 'loras'), encoding='utf-8')
        result = self.start('cuda-1247')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(config.read_text())['path_loras'], [str(host / 'loras')])
        self.assertEqual(json.loads(host_config.read_text(encoding='utf-8-sig')), settings)

    def test_broken_portable_config_is_backed_up_before_launch(self):
        import json
        config = self.root / 'Test-Konfiguration-CUDA.txt'
        original = b'{"default_sampler":\xff'
        config.write_bytes(original)
        result = self.start('cuda-1247')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Damaged config', result.stdout)
        self.assertIn('default_sampler', json.loads(config.read_text()))
        backups = list(self.root.glob(config.name + '.*.corrupted'))
        self.assertEqual([p.read_bytes() for p in backups], [original])

    def test_split_model_root_without_sd_checkpoints(self):
        import json
        root = self.root / 'split weights'
        for folder in ('diffusion_models', 'text_encoders', 'vae'):
            (root / folder).mkdir(parents=True)
        (self.root / 'Modellordner.txt').write_text(str(root), encoding='utf-8')
        result = self.start('cuda-1247')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads((self.root / 'Test-Konfiguration-CUDA.txt').read_text())
        self.assertEqual(data['path_diffusion_models'], [str(root / 'diffusion_models')])
        self.assertEqual(data['path_text_encoders'], [str(root / 'text_encoders')])
        self.assertEqual(data['path_vae'], str(root / 'vae'))
        self.assertNotIn(str(root), data['path_checkpoints'])

    def test_shared_library_keeps_local_and_legacy_encoder_paths(self):
        import json
        root = self.root / 'shared'
        local = self.root / 'Fooocus/models/text_encoders'
        local.mkdir()
        (root / 'clip').mkdir(parents=True)
        (self.root / 'Modellordner.txt').write_text(str(root), encoding='utf-8')
        result = self.start('cuda-1247')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads((self.root / 'Test-Konfiguration-CUDA.txt').read_text())
        self.assertEqual(list(map(Path, data['path_text_encoders'])),
                         [root / 'text_encoders', local, root / 'clip'])

    def test_runtime_folder_is_explicit_and_labeled(self):
        result = self.start('cuda-1247')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('[CPP runtime] Using custom runtime folder cuda-1247.', result.stdout)
        self.assertIn('Benchmark: cuda-mmap-cuda-1247', result.stdout)

    def test_runtime_folder_rejects_traversal_and_graphs_conflict(self):
        result = self.start('../evil')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FOOOCUS_CPP_RUNTIME', result.stderr)
        result = self.start('cuda-1247', graphs='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('schliessen sich aus', result.stderr)

    def test_1265_is_preferred_and_respects_helper_opt_out(self):
        for backend in ('cuda', 'vulkan'):
            folder = self.root / (backend + '-1265')
            folder.mkdir()
            for name in ('sd-cli.exe', 'stable-diffusion.dll', 'stable-diffusion.cpp.txt', f'ggml-{backend}.dll'):
                (folder / name).touch()
            for reuse in ('1', '0'):
                with self.subTest(backend=backend, reuse=reuse):
                    script = self.script().split("assert Path(sys.argv")[0].replace(
                        "sys.argv = ['test_cuda.py']", f"sys.argv = ['test_cuda.py', '{backend}']")
                    script += f"""
import os
assert Path(sys.argv[sys.argv.index('--sd-cpp')+1]) == Path({str(folder)!r}) / 'sd-cli.exe'
assert os.environ['FOOOCUS_CPP_RUNTIME_TAG'] == '7138cbe'
assert os.environ['FOOOCUS_CPP_REUSE'] == '{reuse}'
assert sys.argv[sys.argv.index('--performance-run-label')+1].endswith('{backend}-1265')
"""
                    env = dict(os.environ, FOOOCUS_CPP_RUNTIME='', FOOOCUS_CPP_REUSE=reuse,
                               FOOOCUS_CPP_SPEED='none', FOOOCUS_CPP_GRAPHS='')
                    result = subprocess.run([sys.executable, '-c', script], cwd=self.root, capture_output=True,
                                            text=True, env=env)
                    self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.start('cuda-1247').returncode, 0)

    def test_1307_is_opt_in_checks_the_selected_dll_and_labels_autofit(self):
        for backend in ('cuda', 'vulkan'):
            for version in ('1265', '1307'):
                folder = self.root / (backend + '-' + version)
                folder.mkdir()
                for name in ('sd-cli.exe', 'stable-diffusion.dll', 'stable-diffusion.cpp.txt', f'ggml-{backend}.dll'):
                    (folder / name).touch()
            env = dict(os.environ, FOOOCUS_CPP_RUNTIME='', FOOOCUS_CPP_GRAPHS='', FOOOCUS_CPP_SPEED='none',
                       FOOOCUS_CPP_PLACEMENT='cpu', FOOOCUS_CPP_LORA_REUSE='0')
            for extra, version, reported, cli_commit, expected in (
                    ([], '1265', '7138cbe', '7138cbe', True),
                    (['--cpp-1307', '--auto-fit'], '1307', '0a45f1e', '0a45f1e', True),
                    (['--cpp-1307', '--check'], '1307', '7138cbe', '0a45f1e', False),
                    (['--cpp-1307', '--check'], '1307', '0a45f1e', '7138cbe', False),
                    (['--cpp-1307', '--cpp-1265'], '1307', '0a45f1e', '0a45f1e', False)):
                with self.subTest(backend=backend, extra=extra, cli_commit=cli_commit):
                    script = self.script().split('def probe(')[0] + f"""
import os
sys.argv = {['test_cuda.py', backend, *extra]!r}
expected = Path({str(self.root)!r}) / '{backend}-{version}'
def probe(command, **kwargs):
    if '--check' in command:
        assert Path(command[-2]) == expected / 'stable-diffusion.dll'
        print('checked native helper')
        return subprocess.CompletedProcess(command, 0, 'CPP C API: {reported}', '')
    assert Path(command[0]) == expected / 'sd-cli.exe'
    if '--version' in command:
        return subprocess.CompletedProcess(command, 0, 'version unknown, commit {cli_commit}', '')
    return subprocess.CompletedProcess(command, 0, 'CUDA0 fake\\nVulkan0 fake', '')
subprocess.run = probe
runpy.run_path('test_cuda.py')
assert Path(sys.argv[sys.argv.index('--sd-cpp')+1]) == expected / 'sd-cli.exe'
assert os.environ['FOOOCUS_CPP_RUNTIME_TAG'] == '{reported}'
label = sys.argv[sys.argv.index('--performance-run-label')+1]
assert label.endswith('{backend}-{version}'), label
assert ('autofit' in label) == {('--auto-fit' in extra)!r}
"""
                    run = subprocess.run([sys.executable, '-B', '-c', script], cwd=self.root, env=env,
                                         capture_output=True, text=True)
                    self.assertEqual(run.returncode == 0, expected, run.stderr)
                    if expected and version == '1307':
                        self.assertIn('checked native helper', run.stdout)
                    if '--check' in extra:
                        if cli_commit != '0a45f1e':
                            self.assertIn('CPP 1307 CLI mismatch', run.stderr)
                            self.assertNotIn('checked native helper', run.stdout)
                        else:
                            self.assertIn('CPP 1307 C API check failed', run.stderr)

    def _runtime(self, backend, version):
        folder = self.root / f'{backend}-{version}'
        folder.mkdir()
        for name in ('sd-cli.exe', 'stable-diffusion.dll', 'stable-diffusion.cpp.txt', f'ggml-{backend}.dll'):
            (folder / name).touch()
        return folder

    def _probe_runtime(self, backend, *args, companion_version='fooocus-inpaint-1, commit 999f489',
                       isolated_cuda=False, legacy_cuda=False):
        script = self.script().split('def probe(')[0] + f"""
import os
sys.argv = {['test_cuda.py', backend, *args]!r}
root = Path.cwd().resolve()
if {isolated_cuda or legacy_cuda!r}:
    # CI sandboxes may reject hard links. Simulate one partial link on
    # unsupported filesystems to check cleanup before the first probe.
    def test_link(src, dst):
        if {legacy_cuda!r} and src.name != 'cudart64_12.dll':
            raise OSError('unsupported hard links')
        assert src.parent == root / ('cuda' if {legacy_cuda!r} else 'cuda-1265')
        dst.touch()
    os.link = test_link
def probe(command, **kwargs):
    exe = Path(command[-2])
    assert kwargs['cwd'] == exe.parent, command
    tag = {{'1265': '7138cbe', '1307': '0a45f1e'}}[exe.parent.name.split('-')[-1]]
    if {isolated_cuda!r}:
        folders = list(map(Path, os.environ['PATH'].split(os.pathsep)))
        assert root / 'cuda-1265' not in folders
        assert {{p.name for p in folders[0].iterdir()}} == {{'cudart64_12.dll','cublas64_12.dll','cublasLt64_12.dll'}}
    if {legacy_cuda!r}:
        folders = list(map(Path, os.environ['PATH'].split(os.pathsep)))
        assert folders[-1] == root / 'cuda'
        assert folders[0] == lib
        assert not list(root.glob('.cpp-cuda-*'))
    if command[-1] == '--check':
        output = 'CPP C API: ' + tag
    elif command[-1] == '--version':
        output = {companion_version!r} if exe.name == 'fooocus-cli.exe' else 'commit ' + tag
    else:
        assert command[-1] == '--list-devices'
        output = 'CUDA0 fake\\nVulkan0 fake'
    return subprocess.CompletedProcess(command, 0, output, '')
subprocess.run = probe
subprocess.call = lambda cmd: print('checked', cmd[-2:]) or 0
runpy.run_path('test_cuda.py')
if '--sd-cpp-inpaint' in sys.argv:
    print('companion argument', sys.argv[sys.argv.index('--sd-cpp-inpaint') + 1])
"""
        env = dict(os.environ, FOOOCUS_CPP_RUNTIME='', FOOOCUS_CPP_GRAPHS='', FOOOCUS_CPP_SPEED='none')
        return subprocess.run([sys.executable, '-B', '-c', script], cwd=self.root, env=env,
                              capture_output=True, text=True)

    def test_automatic_selection_checks_1307_and_explicit_selection_never_switches(self):
        for backend in ('cuda', 'vulkan'):
            self._runtime(backend, '1307')
            result = self._probe_runtime(backend)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('C API 0a45f1e OK', result.stdout)
            self.assertIn(backend + '-1307', result.stdout)
            result = self._probe_runtime(backend, '--cpp-1265')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(backend + '-1265', result.stderr)
        result = self._probe_runtime('check')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("['vulkan', '--check']", result.stdout)
        self.assertIn("['cuda', '--check']", result.stdout)
        broken = self._runtime('vulkan', '1265')
        (broken / 'stable-diffusion.dll').unlink()
        result = self._probe_runtime('vulkan', '--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Incomplete vulkan-1265. Using vulkan-1307', result.stdout)
        self.assertIn('C API 0a45f1e OK', result.stdout)
        result = self._probe_runtime('vulkan', '--cpp-1265')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Incomplete CPP 1265', result.stderr)

    def test_existing_cuda_libraries_are_isolated_from_other_ggml_builds(self):
        previous = self._runtime('cuda', '1265')
        self._runtime('cuda', '1307')
        for dll in self.lib.glob('*.dll'):
            dll.rename(previous / dll.name)
        result = self._probe_runtime('cuda', '--cpp-1307', '--check', isolated_cuda=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(previous), result.stdout)
        self.assertIn('C API 0a45f1e OK', result.stdout)
        self.assertFalse(list(self.root.glob('.cpp-cuda-*')))

    def test_legacy_cuda_is_still_usable_without_hard_links(self):
        self._runtime('cuda', '1265')
        for dll in self.lib.glob('*.dll'):
            dll.rename(self.root / 'cuda' / dll.name)
        result = self._probe_runtime('cuda', '--check', legacy_cuda=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('last on PATH', result.stdout)
        self.assertFalse(list(self.root.glob('.cpp-cuda-*')))
        self.assertNotIn('Exception ignored in atexit', result.stderr)

    def test_vulkan_companion_uses_its_own_folder_and_is_optional(self):
        current = self._runtime('vulkan', '1265') / 'fooocus-cli.exe'
        alternate = self._runtime('vulkan', '1307') / 'fooocus-cli.exe'
        alternate.touch()
        result = self._probe_runtime('vulkan', '--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(alternate), result.stdout)
        self.assertIn('C API 7138cbe OK', result.stdout)
        self.assertIn('fooocus-inpaint-1, commit 999f489', result.stdout)
        self.assertIn('fooocus-cli: Vulkan0', result.stdout)
        result = self._probe_runtime('vulkan')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('companion argument ' + str(alternate), result.stdout)
        current.touch()
        result = self._probe_runtime('vulkan', '--check', companion_version='custom')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(current), result.stdout)
        self.assertIn('Warning: unrecognized optional Inpaint companion', result.stdout)

    def test_1265_rejects_an_incomplete_installation(self):
        folder = self.root / 'cuda-1265'
        folder.mkdir()
        (folder / 'sd-cli.exe').touch()
        result = self.start('')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Incomplete CPP 1265', result.stderr)

    def test_invalid_speed_mode_fails_before_launch(self):
        result = self.start('cuda-1247', speed='sage-specrtum')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FOOOCUS_CPP_SPEED', result.stderr)
        self.assertIn('sage-spectrum', result.stderr)

    def test_default_startup_stays_on_the_installed_cuda_folder(self):
        env = dict(os.environ)
        env.pop('FOOOCUS_CPP_RUNTIME', None)
        result = subprocess.run([sys.executable, '-c', self.script().replace(
            "'cuda-1247' / 'sd-cli.exe'", "'cuda' / 'sd-cli.exe'").replace(
            "'cuda-mmap-cuda-1247'", "'cuda-mmap'")], cwd=self.root, capture_output=True,
            text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
