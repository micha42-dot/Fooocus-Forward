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
        self.assertIn('[CPP runtime] Using the pinned official build in cuda-1247.', result.stdout)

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

    def test_1265_rejects_an_incomplete_installation(self):
        folder = self.root / 'cuda-1265'
        folder.mkdir()
        (folder / 'sd-cli.exe').touch()
        result = self.start('')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Incomplete CPP 1265', result.stderr)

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
