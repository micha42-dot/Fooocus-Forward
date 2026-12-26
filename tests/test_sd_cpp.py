"""Local renderer contract tests without a full model, GPU or installed sd-cli."""

import ast
import json
import math
from importlib.util import find_spec
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from safetensors.numpy import save_file

from modules import flags, sd_cpp
from modules.composition import active_boxes, parse_composition


requires_cv2 = unittest.skipUnless(find_spec('cv2'), 'OpenCV is required for pixel editing')
requires_torch = unittest.skipUnless(find_spec('torch'), 'PyTorch is required for this reference test')


class TestSDCpp(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='sd cpp tests ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'base model.safetensors'
        self.weights = {
            'model.diffusion_model.input_blocks.1.1.attn2.to_k.weight': np.zeros((1, 2048), np.float32),
            'first_stage_model.decoder.conv_in.weight': np.zeros(1, np.float32),
            'conditioner.embedders.0.foo': np.zeros(1, np.float32),
            'conditioner.embedders.1.foo': np.zeros(1, np.float32),
        }
        save_file(self.weights, self.path)
        self.request = sd_cpp.RenderRequest(self.path, 'München & --output wrong.png', 'fog', 64, 80,
                                            42, 4, 5., 'dpmpp_2m_sde_gpu', 'karras', 2)

    def adapter(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({'lora_unet_test.lora_down.weight': np.ones((1, 2), np.float32),
                   'lora_unet_test.lora_up.weight': np.ones((2, 1), np.float32)}, path)
        return path.resolve()

    def test_selected_and_inline_loras_use_real_paths_and_signed_weights(self):
        from modules.util import parse_lora_references_from_prompt
        from PIL import Image

        files = ['A/Grün & Blau.safetensors', 'B/Grün & Blau.safetensors']
        for name in files:
            self.adapter(name)
        prompt = 'a fox, <lora:B/Grün & Blau:-0.25>'
        loras, text = parse_lora_references_from_prompt(prompt, [(files[0], .7)], lora_filenames=files)
        sd_cpp.check_inline_loras(prompt, files, loras)
        req = replace(self.request, prompt=text, loras=sd_cpp.resolve_loras(loras, [self.root]))

        def verify(command, directory, *_):
            self.assertEqual(Path(command[command.index('--lora-model-dir') + 1]), self.root.resolve())
            actual = (directory / 'prompt.txt').read_text(encoding='utf-8')
            self.assertEqual(actual, 'a fox<lora:A/Grün & Blau.safetensors:0.7><lora:B/Grün & Blau.safetensors:-0.25>')
            self.assertEqual((directory / 'negative.txt').read_text(encoding='utf-8'), 'fog')
            self.assertNotIn('Grün', ' '.join(command))
            Image.new('RGB', (64, 80)).save(directory / 'image.png')

        with patch.object(sd_cpp, '_run', side_effect=verify):
            sd_cpp.render(sys.executable, req, lambda: False, Mock())
        self.assertEqual(req.prompt, 'a fox')
        self.assertNotIn('--lora-model-dir', self.request.arguments())

    def test_invalid_or_unresolved_loras_fail_before_sampling(self):
        self.adapter('ok.safetensors')
        for name, strength in [('missing.safetensors', 1.), ('../ok.safetensors', 1.), ('a.ckpt', 1.),
                               (self.path.name, 1.), ('ok.safetensors', float('nan')), ('ok.safetensors', 11.)]:
            with self.subTest(name=name), self.assertRaises(sd_cpp.BackendError):
                sd_cpp.resolve_loras([(name, strength)], [self.root])
        with self.assertRaises(sd_cpp.BackendError):
            sd_cpp.check_inline_loras('foo <lora:missing:0.5>', ['ok.safetensors'], [])
        with self.assertRaises(sd_cpp.BackendError):
            sd_cpp._run([sys.executable, '-c', "print('[W] can not found lora missing')",
                         '--lora-model-dir', '.'], self.root, lambda: False, Mock(), 4, 15)
        warning = sd_cpp._run([sys.executable, '-c', "print('[W] Only (0 / 8) LoRA tensors have been applied')",
                               '--lora-model-dir', '.'], self.root, lambda: False, Mock(), 4, 15)
        self.assertIn('skipped', warning)

    def test_only_full_sdxl_in_model_folder_is_accepted(self):
        check = sd_cpp.sdxl_checkpoint
        self.assertEqual(check(self.path.name, [self.root]), self.path.resolve())
        with self.assertRaises(sd_cpp.BackendError):
            check('../' + self.path.name, [self.root / 'sub'])
        for dim in (768, 1280):
            weights = self.weights.copy()
            weights[next(iter(weights))] = np.zeros((1, dim), np.float32)
            save_file(weights, self.path)
            with self.assertRaises(sd_cpp.BackendError):
                check(self.path.name, [self.root])
        del self.weights['conditioner.embedders.0.foo']
        save_file(self.weights, self.path)
        with self.assertRaises(sd_cpp.BackendError):
            check(self.path.name, [self.root])

    def test_subprocess_uses_private_prompt_files_and_decodes_one_image(self):
        real_popen = subprocess.Popen
        directories = []

        def fake_cli(command, **kwargs):
            directory = kwargs['cwd']
            directories.append(directory)
            self.assertNotIn(self.request.prompt, command)
            self.assertNotIn('--preview', command)
            self.assertNotIn('--cache-mode', command)
            self.assertEqual((directory / 'prompt.txt').read_text(encoding='utf-8'), self.request.prompt)
            self.assertEqual((directory / 'negative.txt').read_text(encoding='utf-8'), 'fog')
            self.assertIn('dpm++2m_sde_bt', command)
            self.assertIn('brownian_tree_rng=cuda', command)
            self.assertIn(str(self.path.resolve()), command)
            self.assertNotIn('shell', kwargs)
            return real_popen([sys.executable, '-c',
                               "from PIL import Image; import time; print('2/4',flush=True); time.sleep(.4); "
                               "Image.new('RGB',(64,80),(4,5,6)).save('image.png')"], **kwargs)

        progress = Mock()
        with patch.object(subprocess, 'Popen', side_effect=fake_cli):
            result = sd_cpp.render(sys.executable, self.request, lambda: False, progress)
        self.assertEqual(result.shape, (80, 64, 3))
        np.testing.assert_array_equal(result[0, 0], [4, 5, 6])
        progress.assert_called_once_with(2)
        self.assertFalse(directories[0].exists())

    def test_invalid_settings_and_cancel_do_not_start_a_process(self):
        with patch.object(subprocess, 'Popen') as popen:
            for change in (dict(scheduler='edm_playground_v2.5'), dict(sampler='uni_pc'), dict(width=0),
                           dict(steps=0), dict(seed=-1), dict(clip_skip=0), dict(prompt='<lora:test:1>')):
                with self.assertRaises(sd_cpp.BackendError):
                    sd_cpp.render(sys.executable, replace(self.request, **change), lambda: False, Mock())
            with self.assertRaises(sd_cpp.Cancelled):
                sd_cpp.render(sys.executable, self.request, lambda: True, Mock())
            popen.assert_not_called()

    def test_cpp_sampler_mapping_and_limits(self):
        self.assertEqual(len(set(sd_cpp.SAMPLERS.values())), 21)
        for sampler, name in sd_cpp.SAMPLERS.items():
            args = replace(self.request, sampler=sampler).arguments()
            self.assertEqual(args[args.index('--sampling-method') + 1], name)
        self.assertEqual(sd_cpp.SAMPLERS['ddim'], 'euler')
        self.assertNotIn('dpmpp_sde_gpu', sd_cpp.SAMPLERS)
        with self.assertRaisesRegex(sd_cpp.BackendError, 'masked DDIM'):
            replace(self.request, sampler='ddim', mask=np.ones((80, 64), np.uint8)).arguments()
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Turbo'):
            replace(self.request, scheduler='turbo', steps=11).arguments()

    def test_ddim_uniform_preserves_cpp_non_divisor_schedule(self):
        betas = np.linspace(math.sqrt(.00085), math.sqrt(.012), 1000) ** 2
        alphas = np.cumprod(1. - betas)
        table = np.sqrt((1. - alphas) / alphas)
        expected = {
            4: [751, 501, 251, 1],
            7: [995, 853, 711, 569, 427, 285, 143],
            30: list(range(991, 0, -33))[:30],
        }
        for steps, indices in expected.items():
            with self.subTest(steps=steps):
                levels = sd_cpp.custom_sigmas('ddim_uniform', steps, 'euler')
                self.assertEqual(len(levels), steps + 1)
                self.assertEqual(levels[-1], 0.)
                np.testing.assert_allclose(levels, table[indices].tolist() + [0.], rtol=1e-6)
        # Classic's loop retains the final timestep 1 for 7 and 30 steps;
        # Forward deliberately keeps its existing truncated CPP sequence.
        self.assertEqual(expected[7][-1], 143)
        self.assertEqual(expected[30][-1], 34)

    @requires_torch
    def test_custom_sdxl_schedules(self):
        import torch
        # Standard Fooocus SDXL noise table, sampled at the original training timesteps.
        betas = torch.linspace(.00085 ** .5, .012 ** .5, 1000, dtype=torch.float64).square()
        alphas = (1 - betas).cumprod(0)
        table = ((1 - alphas) / alphas).sqrt().float()
        for scheduler, indices in [('turbo', [999, 899, 799, 699]), ('ddim_uniform', [751, 501, 251, 1])]:
            args = replace(self.request, scheduler=scheduler).arguments()
            self.assertNotIn('--scheduler', args)
            levels = list(map(float, args[args.index('--sigmas') + 1].split(',')))
            np.testing.assert_allclose(levels, table[indices].tolist() + [0.], rtol=1e-6)
        args = replace(self.request, sampler='tcd', scheduler='tcd', steps=7).arguments()
        self.assertEqual(args[args.index('--eta') + 1], '0.3')
        levels = list(map(float, args[args.index('--sigmas') + 1].split(',')))
        np.testing.assert_allclose(levels, table[[999, 859, 719, 579, 439, 299, 159]].tolist() + [0.], rtol=1e-6)

    def test_portable_launcher_uses_fooocus_defaults_without_changing_host_config(self):
        project = Path(__file__).resolve().parents[1]
        preset = json.loads((project / 'presets/default.json').read_text(encoding='utf-8'))
        launcher = self.root / 'test_start.py'
        launcher.write_bytes((project / 'tools/sd_cpp/portable_start.py').read_bytes())
        app = self.root / 'Fooocus'
        (app / 'models/checkpoints').mkdir(parents=True)
        (app / 'launch.py').touch()
        (app / 'config.txt').write_text('{}')
        (self.root / 'vulkan').mkdir()
        (self.root / 'vulkan/sd-cli.exe').touch()
        script = ("import sys,runpy,unittest.mock; sys.modules['launch']=sys.modules['__main__']; "
                  "sys.modules['torch']=unittest.mock.Mock(); "
                  "sys.argv=['test_start.py','vulkan']; runpy.run_path('test_start.py')")
        # Use the project modules and stub launch to avoid any download or server.
        script = f"import sys; sys.path.insert(0, {str(project)!r}); " + script

        def start():
            subprocess.run([sys.executable, '-c', script], cwd=self.root, check=True, stdout=subprocess.PIPE)
            self.assertEqual((app / 'config.txt').read_text(), '{}')
            return json.loads((self.root / 'Test-Konfiguration.txt').read_text(encoding='utf-8'))

        data = start()
        self.assertNotIn('Fooocus V2', data['default_styles'])
        self.assertEqual(data['default_loras'][0][1], 'None')
        (app / 'models/loras').mkdir(exist_ok=True)
        (app / 'models/loras' / preset['default_loras'][0][1]).touch()
        expansion = app / 'models/prompt_expansion/fooocus_expansion'
        expansion.mkdir(parents=True)
        for name in ('positive.txt', 'config.json', 'pytorch_model.bin', 'tokenizer.json'):
            (expansion / name).touch()
        data = start()
        for key in ('default_sampler', 'default_scheduler', 'default_performance', 'default_styles',
                    'default_cfg_scale', 'default_sample_sharpness', 'default_aspect_ratio', 'default_loras'):
            self.assertEqual(data[key], preset[key])
        self.assertEqual(data['default_image_number'], 2)
        from modules.config_persistence import save_sampling_defaults, reset_sampling_defaults
        config_file = self.root / 'Test-Konfiguration.txt'
        save_sampling_defaults(config_file, 'heun', 'simple')
        data = start()
        self.assertEqual((data['default_sampler'], data['default_scheduler']), ('heun', 'simple'))
        reset_sampling_defaults(config_file)
        data = start()
        self.assertEqual((data['default_sampler'], data['default_scheduler']),
                         (preset['default_sampler'], preset['default_scheduler']))

    def test_portable_cuda_reuses_torch_dlls_and_rejects_cpu_only_cli(self):
        project = Path(__file__).resolve().parents[1]
        launcher = self.root / 'test_cuda.py'
        launcher.write_bytes((project / 'tools/sd_cpp/portable_start.py').read_bytes())
        app = self.root / 'Fooocus'
        (app / 'models/checkpoints').mkdir(parents=True)
        (app / 'launch.py').write_text('raise AssertionError("unexpected UI launch")')
        (self.root / 'Test-Konfiguration.txt').write_text('unchanged')
        cli = self.root / 'cuda'
        cli.mkdir()
        (cli / 'sd-cli.exe').touch()
        (cli / 'ggml-cuda.dll').touch()
        lib = self.root / 'python_embeded/Lib/site-packages/torch/lib'
        lib.mkdir(parents=True)
        for dll in ('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'):
            (lib / dll).touch()
        script = f"""
import os, sys, runpy, subprocess
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, {str(project)!r})
cpu_only = 'cpu-only' in sys.argv
sys.argv = ['test_cuda.py', *[a for a in sys.argv[1:] if a != 'cpu-only']]
use_mmap = '--no-mmap' not in sys.argv
conv_off = '--conv-off' in sys.argv
lib = Path({str(lib)!r})
torch = sys.modules['torch'] = Mock()
torch.__file__ = str(lib.parent / '__init__.py')
torch.cuda.is_available.return_value = True
torch.cuda.get_device_name.return_value = 'RTX 4060'
sys.modules['launch'] = sys.modules['__main__']
def probe(command, **kwargs):
    assert Path(command[0]) == Path({str(cli)!r}).resolve() / 'sd-cli.exe'
    assert command[1:] == ['--list-devices']
    assert Path(os.environ['PATH'].split(os.pathsep)[0]) == lib.resolve()
    devices = 'CPU  test' if cpu_only else 'CUDA0\\tRTX 4060\\nCPU\\ttest'
    return subprocess.CompletedProcess(command, 0, devices, '')
subprocess.run = probe
runpy.run_path('test_cuda.py')
assert '--always-cpu' not in sys.argv
assert Path(sys.argv[sys.argv.index('--sd-cpp')+1]) == Path({str(cli)!r}).resolve() / 'sd-cli.exe'
assert os.environ['FOOOCUS_CPP_DEVICE'] == 'cuda'
assert os.environ['FOOOCUS_CPP_MMAP'] == str(int(use_mmap))
assert os.environ['FOOOCUS_CPP_CONV_OFF'] == str(int(conv_off))
label = ('cuda-mmap' if use_mmap else 'cuda') + ('-conv-off' if conv_off else '')
assert sys.argv[sys.argv.index('--performance-run-label')+1] == label
"""
        def start(*args):
            return subprocess.run([sys.executable, '-c', script, *args], cwd=self.root, capture_output=True, text=True)

        config = self.root / 'Test-Konfiguration-CUDA.txt'
        result = start('cpu-only')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('kein CUDA0', result.stderr)
        result = start('--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('[CUDA] sd-cli: CUDA0', result.stdout)
        self.assertFalse(config.exists())
        result = start()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(config.exists())
        result = start('cuda', '--no-mmap')
        self.assertEqual(result.returncode, 0, result.stderr)
        result = start('cuda', '--conv-off')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('cuda-mmap-conv-off', result.stdout)
        self.assertEqual((self.root / 'Test-Konfiguration.txt').read_text(), 'unchanged')

    def test_portable_vulkan_checks_without_cuda_or_models(self):
        project = Path(__file__).resolve().parents[1]
        launcher = self.root / 'test_vulkan.py'
        launcher.write_bytes((project / 'tools/sd_cpp/portable_start.py').read_bytes())
        (self.root / 'Fooocus').mkdir()
        (self.root / 'Fooocus/launch.py').touch()
        (self.root / 'vulkan').mkdir()
        (self.root / 'vulkan/sd-cli.exe').touch()
        script = """
import sys, runpy, subprocess
from pathlib import Path
def probe(command, **kwargs):
    assert Path(command[0]).parent.name == 'vulkan'
    assert command[1:] == ['--list-devices']
    return subprocess.CompletedProcess(command, 0, 'Vulkan0\\tGPU\\nCPU\\tCPU', '')
subprocess.run = probe
sys.argv = ['test_vulkan.py', *sys.argv[1:]]
runpy.run_path('test_vulkan.py')
"""
        def check(*args):
            return subprocess.run([sys.executable, '-c', script, *args, '--check'], cwd=self.root,
                                  text=True, capture_output=True)
        result = check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('CUDA-Paket', result.stderr)
        result = check('vulkan')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Vulkan0', result.stdout)
        self.assertFalse((self.root / 'Test-Konfiguration.txt').exists())

    def test_cuda_mmap_for_stock_text_and_image_paths(self):
        import os
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_MMAP='1'):
            self.assertIn('--mmap', self.request.arguments())
            edit = replace(self.request, init_image=np.zeros((80, 64, 3), np.uint8))
            self.assertIn('--mmap', edit.arguments())
            self.assertNotIn('--mmap', replace(self.request, image_prompts=Mock()).arguments())
            companion = replace(edit, mask=np.full((80, 64), 255, np.uint8), fooocus=Mock(mode='empty'))
            self.assertNotIn('--mmap', companion.arguments())
            os.environ['FOOOCUS_CPP_DEVICE'] = 'vulkan'
            self.assertNotIn('--mmap', edit.arguments())
            self.assertNotIn('--mmap', self.request.arguments())
            os.environ.update(FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_MMAP='0')
            self.assertNotIn('--mmap', self.request.arguments())

    def test_conv_override_changes_only_cuda_text_to_image_unet(self):
        import os
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_MMAP='1',
                        FOOOCUS_CPP_CONV_OFF='0', FOOOCUS_CPP_BATCH_CFG='0'):
            baseline = self.request.arguments()
            self.assertNotIn('--conv-direct', baseline)
            os.environ['FOOOCUS_CPP_CONV_OFF'] = '1'
            args = self.request.arguments()
            index = args.index('--conv-direct')
            self.assertEqual(args[index+1], 'auto,diffusion=off')
            self.assertEqual(args[:index] + args[index+2:], baseline)
            edit = replace(self.request, init_image=np.zeros((80, 64, 3), np.uint8))
            self.assertNotIn('--conv-direct', edit.arguments())
            self.assertNotIn('--conv-direct', replace(self.request, image_prompts=Mock()).arguments())
            os.environ['FOOOCUS_CPP_BATCH_CFG'] = '1'
            self.assertNotIn('--conv-direct', self.request.arguments())
            os.environ['FOOOCUS_CPP_DEVICE'] = 'vulkan'
            self.assertNotIn('--conv-direct', self.request.arguments())

    def test_batch_cfg_is_opt_in_and_preserves_sampling_and_loras(self):
        import os
        from PIL import Image
        request = replace(self.request, prompt='forest "test"\nnext line', steps=30,
                          loras=((self.adapter('offset.safetensors'), .1),), seed=3063097156519236859)

        def verify(command, directory, *_):
            self.assertEqual(command[1:7], ['-M', 'dgl', '--script', 'cfg.dgl', '--verbose', '--mmap'])
            self.assertNotIn('--extra-sample-args', command)
            self.assertNotIn(request.prompt, ' '.join(command))
            code = (directory / 'cfg.dgl').read_text(encoding='utf-8')
            self.assertIn(json.dumps(request.prompt), code)
            self.assertIn('weights = [0.1]', code)
            self.assertIn('seed = 3063097156519236859', code)
            self.assertIn('scheduler = "karras", steps = 30', code)
            self.assertIn('method = "dpm++2m_sde_bt"', code)
            self.assertIn('brownian_tree_rng=cuda', code)
            self.assertIn('observer = preview()', code)
            self.assertIn('match_tokens(pos0, n)', code)
            self.assertIn('match_tokens(neg0, p)', code)
            self.assertIn('vector = cond.vector', code)
            self.assertNotIn('tiling()', code)
            Image.new('RGB', (64, 80)).save(directory / 'image.png')

        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_MMAP='1', FOOOCUS_CPP_BATCH_CFG='0'):
            self.assertNotIn('--script', request.arguments())
            os.environ['FOOOCUS_CPP_BATCH_CFG'] = '1'
            with patch.object(sd_cpp, '_run', side_effect=verify):
                sd_cpp.render(sys.executable, request, lambda: False, Mock(), preview=Mock())
            for change in (dict(negative=''), dict(cfg=1.), dict(ucache=True), dict(vae_tiling=True),
                           dict(vae=self.path), dict(sampler='lcm'), dict(scheduler='simple'),
                           dict(init_image=np.zeros((80, 64, 3), np.uint8))):
                self.assertNotIn('--script', replace(request, **change).arguments())
            os.environ['FOOOCUS_CPP_DEVICE'] = 'vulkan'
            self.assertNotIn('--script', request.arguments())

    def test_batch_cfg_diagnostics_and_error_are_distinct_from_ip_adapter(self):
        np.save(self.root / 'cfg-lengths.npy', np.array([77, 154, 154, 154], dtype=np.int64))
        with patch('builtins.print') as output:
            sd_cpp._run([sys.executable, '-c', 'pass', 'cfg.dgl'], self.root, lambda: False, Mock(), 4, 10)
        output.assert_any_call('[sd-cli] CFG tokens (+/-): 77/154 -> 154/154', flush=True)
        with self.assertRaisesRegex(sd_cpp.BackendError, 'batched CFG'):
            sd_cpp._run([sys.executable, '-c', 'raise SystemExit(1)', 'cfg.dgl'], self.root,
                        lambda: False, Mock(), 4, 10)

    def test_vram_pressure_distinguishes_own_native_weights_from_other_processes(self):
        gib = 1024 ** 3
        cuda, warn = Mock(), Mock()
        cuda.mem_get_info.return_value = (2 * gib, 8 * gib)
        cuda.memory_reserved.return_value = 5 * gib
        cuda.get_device_name.return_value = 'Test GPU'
        sd_cpp.report_vram(cuda, sd_cpp.NATIVE, warn)
        warn.assert_not_called()
        sd_cpp.report_vram(cuda, sd_cpp.SD_CPP, warn)
        self.assertIn('Low VRAM', warn.call_args.args[0])
        cuda.mem_get_info.side_effect = RuntimeError('No CUDA context')
        sd_cpp.report_vram(cuda, sd_cpp.SD_CPP, warn)
        warn.assert_called_once()

    def test_stop_timeout_and_failed_process_are_reaped(self):
        for cancel, timeout, script, error in (
            (True, 20, 'import time; time.sleep(20)', sd_cpp.Cancelled),
            (False, 0, 'import time; time.sleep(20)', sd_cpp.BackendError),
            (False, 20, 'raise SystemExit(13)', sd_cpp.BackendError),
        ):
            with self.subTest(script=script, cancel=cancel), self.assertRaises(error):
                sd_cpp._run([sys.executable, '-c', script], self.root, lambda: cancel, Mock(), 4, timeout)
        (self.root / 'render.log').unlink()

    def test_no_result_or_wrong_dimensions_fail_closed(self):
        from PIL import Image

        def wrong_size(command, directory, *_):
            Image.new('RGB', (32, 32)).save(directory / 'image.png')

        for effect in (None, wrong_size):
            with patch.object(sd_cpp, '_run', side_effect=effect), self.assertRaises(sd_cpp.BackendError):
                sd_cpp.render(sys.executable, self.request, lambda: False, Mock())

    def test_ui_inputs_reach_the_worker_with_and_without_the_optional_selector(self):
        import args_manager
        from modules import config
        from modules.composition import EMPTY_COMPOSITION

        root = Path(__file__).resolve().parents[1]
        source = (root / 'webui.py').read_text(encoding='utf-8')
        # Execute the actual control ordering. composition.js writes to the final input.
        start = source.index('ctrls = [currentTask, generate_image_grid]')
        end = source.index('def parse_meta(', start)
        controls = ast.parse(source[start:end].replace('\n        ', '\n'))
        tree = ast.parse((root / 'modules/async_worker.py').read_bytes())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'AsyncTask')
        env = dict(sd_cpp=sd_cpp, modules=SimpleNamespace(config=config), EMPTY_COMPOSITION=EMPTY_COMPOSITION)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<task>', 'exec'), env)
        inputs = {n.id: False for n in ast.walk(controls) if isinstance(n, ast.Name)}
        inputs.update(args_manager=args_manager, renderer=sd_cpp.SD_CPP, cpp_ucache=True, cpp_tiled_vae=True, image_seed=42,
                      style_selections=[], performance_selection=flags.Performance.SPEED.value,
                      lora_ctrls=[False, 'None', 1.] * config.default_max_lora_number,
                      z_loras=[False, 'None', 1.] * config.default_max_lora_number,
                      flux_loras=[False, 'None', 1.] * config.default_max_lora_number,
                      flux3_loras=[False, 'None', 1.] * config.default_max_lora_number,
                      krea_loras=[False, 'None', 1.] * config.default_max_lora_number,
                      ip_ctrls=[None, 1, 1, ''] * config.default_controlnet_image_count,
                      freeu_ctrls=[False] * 5, inpaint_ctrls=[False] * 8,
                      enhance_ctrls=[False, '', '', '', 'sam', '', '', .2, .3, 0,
                                     False, 'None', .3, .618, 0, False, False] * config.default_enhance_tabs,
                      metadata_scheme=flags.MetadataScheme.FOOOCUS.value, composition_data=EMPTY_COMPOSITION)
        for path, expected in ((None, sd_cpp.NATIVE), ('sd-cli', sd_cpp.SD_CPP), ('sd-cli', sd_cpp.COMPARE)):
            if path:
                inputs['renderer'] = expected
            with patch.object(args_manager.args, 'sd_cpp', path):
                exec(compile(controls, '<controls>', 'exec'), inputs)
                self.assertEqual(inputs['ctrls'][-1], EMPTY_COMPOSITION)
                values = inputs['ctrls'][1:]
                task = env['AsyncTask'](values)
                self.assertEqual(values, [])
                self.assertEqual(task.renderer, expected)
                self.assertEqual(task.cpp_ucache, expected in (sd_cpp.COMPARE, sd_cpp.SD_CPP))
                self.assertEqual(task.cpp_tiled_vae, expected in (sd_cpp.COMPARE, sd_cpp.SD_CPP))
                self.assertEqual(task.composition, EMPTY_COMPOSITION)
                for tab in ('desc', 'metadata', 'inpaint', 'ip', 'uov', 'enhance'):
                    inputs.update(input_image_checkbox=True, current_tab=tab,
                                  enhance_checkbox=True, enhance_uov_method=flags.disabled)
                    exec(compile(controls, '<controls>', 'exec'), inputs)
                    task = env['AsyncTask'](inputs['ctrls'][1:])
                    self.assertEqual(task.input_image_checkbox, tab not in ('desc', 'metadata'))
                    self.assertFalse(task.should_enhance)

    def test_previous_tab_supplies_missing_tiled_vae_before_gradio_validation(self):
        source = (Path(__file__).resolve().parents[1] / 'webui.py').read_bytes()
        cls = next(node for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == 'FooocusBlocks')

        class Blocks:
            def preprocess_data(self, index, inputs, state):
                return inputs

        gr = SimpleNamespace(Blocks=Blocks, Error=ValueError, Warning=Mock())
        env = dict(gr=gr, sd_cpp=sd_cpp, get_task=Mock(), cpp_tiled_vae=SimpleNamespace(_id=120),
                   args_manager=SimpleNamespace(args=SimpleNamespace(sd_cpp='sd-cli')))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<blocks>', 'exec'), env)
        root = env['FooocusBlocks']()
        root.fns = [SimpleNamespace(fn=env['get_task'])]
        root.dependencies = [{'inputs': list(range(173))}]
        for mode in (sd_cpp.NATIVE, sd_cpp.SD_CPP, sd_cpp.COMPARE):
            old = [None] * 118 + [mode, True, True, 'face'] + [''] * 49 + ['{"boxes":[]}']
            upgraded = root.preprocess_data(0, old, {})
            self.assertEqual(len(old), 172)
            self.assertEqual(upgraded[118:121], [mode, mode != sd_cpp.COMPARE, False])
            self.assertEqual(upgraded[121:], old[120:])
            current = old[:120] + [True] + old[120:]
            self.assertIs(root.preprocess_data(0, current, {}), current)
            for invalid in (old[:-1], current[:-1]):
                invalid[2] = 'private text'
                with self.assertRaisesRegex(ValueError, 'Refresh') as error:
                    root.preprocess_data(0, invalid, {})
                self.assertNotIn('private text', str(error.exception))
        root.fns[0].fn = Mock()
        self.assertIs(root.preprocess_data(0, old, {}), old)

    def worker_fixture(self):
        path = Path(__file__).resolve().parents[1] / 'modules/async_worker.py'
        nodes = [n for n in ast.walk(ast.parse(path.read_bytes())) if isinstance(n, ast.FunctionDef)
                 and n.name in ('run_generation', 'run_comparison_reference', 'sd_cpp_handler', 'apply_overrides',
                                'prepare_cpp_edit', 'read_inpaint_input', 'apply_outpaint', 'render_cpp_pass',
                                'enhance_cpp', 'expand_cpp_prompts')]
        manager = SimpleNamespace(interrupt_processing_mutex=threading.Lock(), interrupt_current_processing=Mock())
        job = SimpleNamespace(
            renderer=sd_cpp.NATIVE, cpp_ucache=False, cpp_tiled_vae=False, last_stop=False, base_model_name=self.path.name,
            input_image_checkbox=False, enhance_checkbox=False, composition=None, uov_method='Disabled',
            mixing_image_prompt_and_inpaint=False, mixing_image_prompt_and_vary_upscale=False,
            current_tab='ip', cn_tasks={}, skipping_cn_preprocessor=False, debugging_cn_preprocessor=False,
            overwrite_vary_strength=-1, overwrite_upscale_strength=-1,
            disable_preview=False, enhance_ctrls=[], enhance_uov_method=flags.disabled, original_steps=30,
            save_final_enhanced_image_only=False, debugging_enhance_masks_checkbox=False,
            enhance_uov_prompt_type=flags.enhancement_uov_prompt_type_original,
            enhance_uov_processing_order=flags.enhancement_uov_after,
            outpaint_selections=[], inpaint_strength=.5, inpaint_respective_field=.618,
            inpaint_engine='v2.6', inpaint_disable_initial_latent=False, inpaint_additional_prompt='',
            debugging_inpaint_preprocessor=False, inpaint_advanced_masking_checkbox=False,
            invert_mask_checkbox=False, inpaint_erode_or_dilate=0,
            results=[], yields=[], interrupted=False, save_metadata_to_images=False, warn=Mock(),
            refiner_model_name='None', vae_name=flags.default_vae, performance_selection=flags.Performance.SPEED,
            guidance_mode='Standard', freeu_enabled=False, deep_cache_profile='off', tomesd_profile='off',
            translate_prompts=False, style_selections=[], prompt='tree', negative_prompt='fog',
            image_number=2, disable_seed_increment=False, aspect_ratios_selection='64×80',
            steps=30, overwrite_step=4, refiner_switch=.8, overwrite_switch=-1, overwrite_width=-1,
            overwrite_height=-1, sampler_name='euler', scheduler_name='normal', clip_skip=2, cfg_scale=4.,
            black_out_nsfw=True, disable_intermediate_results=False)
        tasks = [dict(positive=['tree'], negative=['fog'], task_seed=seed) for seed in (42, 43)]
        config = SimpleNamespace(paths_checkpoints=[self.root], paths_loras=[self.root], default_black_out_nsfw=False)
        from modules.util import HWC3, erode_or_dilate, resample_image
        config.path_upscale_models = config.path_vae = config.path_fooocus_expansion = self.root
        # These tests mock the renderer. Keep worker decorators callable on CPU-only test hosts.
        if find_spec('torch'):
            import torch
        else:
            torch = SimpleNamespace(no_grad=lambda: lambda fn: fn, inference_mode=lambda: lambda fn: fn,
                                    cuda=SimpleNamespace(is_available=lambda: False, OutOfMemoryError=MemoryError))
        env = dict(torch=torch, sd_cpp=sd_cpp, flags=flags, Performance=flags.Performance, time=time,
                   np=np, HWC3=HWC3, erode_or_dilate=erode_or_dilate, resample_image=resample_image,
                   handler=Mock(), pipeline=Mock(), performance_metrics=Mock(), apply_patch_settings=Mock(),
                   prepare_prompt_tasks=Mock(return_value=(tasks, [], True)), external_api=Mock(),
                   active_boxes=active_boxes, parse_composition=parse_composition, fooocus_expansion='Fooocus V2',
                   progressbar=Mock(), save_and_log=Mock(), yield_result=Mock(), inpaint_worker=Mock(),
                   default_censor=Mock(return_value=['checked']), GUIDANCE_STANDARD='Standard',
                   persist_last_enhancement=Mock(),
                   args_manager=SimpleNamespace(args=SimpleNamespace(sd_cpp=sys.executable, performance_log=None,
                                                                     sam3_url='http://127.0.0.1:7866')),
                   modules=SimpleNamespace(config=config),
                   ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=manager)))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), env)
        return env, job, tasks

    def mock_reference_catalog(self):
        from hashlib import sha256
        from modules import sd_cpp_downloads as downloads
        entries = tuple((folder, name, replace(asset, size=6, sha256=sha256(b'weight').hexdigest()))
                        for folder, name, asset in downloads.SD_REFERENCE_FILES)
        catalog = patch.object(downloads, 'SD_REFERENCE_FILES', entries)
        catalog.start()
        self.addCleanup(catalog.stop)

    @requires_torch
    def test_cpp_image_prompt_and_face_use_local_adapters_with_independent_stops(self):
        import torch
        self.mock_reference_catalog()
        from modules import sd_cpp_ip
        from PIL import Image
        from safetensors.torch import load_file

        config = SimpleNamespace(path_controlnet=self.root, path_clip_vision=self.root)
        (self.root / 'clip_vision_vit_h.safetensors').write_bytes(b'weight')
        adapter = self.root / 'ip-adapter-plus_sdxl_vit-h.bin'
        torch.save({'image_proj': {'latents': torch.ones(1, 16, 64)},
                    'ip_adapter': {'1.to_k_ip.weight': torch.eye(64)}}, adapter)
        face = self.root / 'ip-adapter-plus-face_sdxl_vit-h.safetensors'
        face.write_bytes(b'weight')
        save_file({'data': np.ones((1, 16, 2048), np.float16)}, self.root / 'fooocus_ip_negative.safetensors')
        source = np.full((32, 48, 3), 91, np.uint8)
        job = SimpleNamespace(skipping_cn_preprocessor=True, cn_tasks={
            flags.cn_ip: [(source, .5, .6), (source, 1, .2)],
            flags.cn_ip_face: [(source, .9, .75)]})
        refs = sd_cpp_ip.prepare(job, config)
        prompt = 'München "quoted"\n} # text'
        request = replace(self.request, image_prompts=refs, prompt=prompt,
                          loras=((self.adapter('test.safetensors'), -.5),), vae=self.root / 'vae.safetensors')
        work = []

        def verify(command, directory, *_):
            work.append(directory)
            self.assertEqual(command[1:5], ['-M', 'dgl', '--script', 'ip.dgl'])
            self.assertEqual(command[5:], ['--preview', 'on', '--preview-path', 'preview-%03d.png',
                                            '--preview-interval', '1'])
            self.assertNotIn(prompt, ' '.join(command))
            code = (directory / 'ip.dgl').read_text(encoding='utf-8')
            self.assertEqual(code.count('ip_adapter::load('), 2)
            self.assertEqual(code.count('ip_adapter::apply('), 6)
            self.assertIn('strength = 0.75, end_sigma = t_to_sigma(schedule, t = 0.100000)', code)
            self.assertIn('strength = 0.6, end_sigma = t_to_sigma(schedule, t = 0.500000)', code)
            self.assertIn('weights = [-0.5]', code)
            self.assertIn('vae.safetensors', code)
            self.assertIn('observer = preview()', code)
            self.assertNotIn(prompt, code)
            self.assertIn(face.resolve().as_posix(), code)
            self.assertEqual(np.load(directory / 'negative.npy').shape, (16, 2048))
            flat = load_file(str(directory / 'adapter-0.safetensors'))
            self.assertEqual(set(flat), {'image_proj.latents', 'ip_adapter.1.to_k_ip.weight'})
            self.assertFalse((directory / 'adapter-1.safetensors').exists())
            for i in range(3):
                with Image.open(directory / f'ref-{i}.png') as ref:
                    self.assertEqual(ref.size, (224, 224))
            Image.new('RGB', (64, 80)).save(directory / 'image.png')

        with patch.object(sd_cpp, '_run', side_effect=verify):
            sd_cpp.render(sys.executable, request, lambda: False, Mock(), preview=Mock())
        self.assertFalse(work[0].exists())
        self.assertTrue(adapter.exists())
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Mixing'):
            replace(request, init_image=np.zeros((80, 64, 3), np.uint8)).arguments()

    @requires_cv2
    @requires_torch
    def test_cpp_image_prompt_checks_local_files_and_uses_native_crop(self):
        from modules import sd_cpp_ip

        config = SimpleNamespace(path_controlnet=self.root, path_clip_vision=self.root)
        image = np.zeros((128, 128, 3), np.uint8)
        job = SimpleNamespace(skipping_cn_preprocessor=False, cn_tasks={flags.cn_ip_face: [(image, .9, .75)]})
        with self.assertRaisesRegex(sd_cpp.BackendError, 'plus-face'):
            sd_cpp_ip.prepare(job, config)
        self.mock_reference_catalog()
        for name in ('ip-adapter-plus-face_sdxl_vit-h.bin', 'clip_vision_vit_h.safetensors'):
            (self.root / name).write_bytes(b'weight')
        with self.assertRaisesRegex(sd_cpp.BackendError, 'detection_Resnet50'):
            sd_cpp_ip.prepare(job, config)
        for name in ('detection_Resnet50_Final.pth', 'parsing_parsenet.pth'):
            (self.root / name).touch()
        with patch('extras.face_crop.crop_image', return_value=image) as crop:
            refs = sd_cpp_ip.prepare(job, config)
        crop.assert_called_once()
        self.assertIsNone(refs.negative)
        with self.assertRaises(sd_cpp.BackendError):
            refs.write(self.root, self.request, lambda: False, False)
        with self.assertRaises(sd_cpp.Cancelled):
            refs.write(self.root, self.request, lambda: True, False)
        for kind, stop, weight in [(flags.cn_canny, .5, 1), (flags.cn_cpds, .5, 1),
                                   (flags.cn_ip, 0, 1), (flags.cn_ip, 1, float('nan'))]:
            job.cn_tasks = {kind: [(image, stop, weight)]}
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp_ip.prepare(job, config)

    @requires_cv2
    def test_cpp_image_prompt_worker_accepts_empty_prompt_and_resets_references_for_enhance(self):
        env, job, tasks = self.worker_fixture()
        del tasks[1:]
        env['modules'].config.path_clip_vision = env['modules'].config.path_controlnet = self.root
        self.mock_reference_catalog()
        for name in ('clip_vision_vit_h.safetensors', 'ip-adapter-plus_sdxl_vit-h.safetensors'):
            (self.root / name).write_bytes(b'weight')
        job.renderer, job.input_image_checkbox, job.enhance_checkbox = sd_cpp.SD_CPP, True, True
        job.enhance_uov_method = flags.subtle_variation
        job.black_out_nsfw = False
        job.prompt, tasks[0]['positive'] = '', ['']
        pixels = np.full((80, 64, 3), 101, np.uint8)
        job.cn_tasks = {flags.cn_ip: [(pixels, .5, .6)]}
        with patch.object(sd_cpp, 'render', side_effect=[pixels, pixels]) as render:
            env['run_generation'](job)
        first, second = render.call_args_list
        req = first.args[1]
        self.assertIn('ip.dgl', req.arguments())
        self.assertEqual(req.prompt, '')
        self.assertIsNone(second.args[1].image_prompts)
        self.assertEqual(env['save_and_log'].call_count, 2)

    def test_img2img_preserves_full_step_count_for_each_fooocus_strength(self):
        image = np.zeros((80, 64, 3), np.uint8)
        for strength in (1., .85, .5, .382, .28, .01):
            req = replace(self.request, init_image=image, strength=strength, steps=30)
            args = req.arguments()
            schedule = int(args[args.index('--steps') + 1])
            fraction = np.float32(args[args.index('--strength') + 1])
            self.assertEqual(schedule, int(30 / strength))
            self.assertEqual(min(int(fraction * schedule) + 1, schedule), 30)
            self.assertEqual(req.sampling_steps, 30)

    @requires_torch
    def test_fooocus_inpaint_uses_local_head_and_indexes_zip_without_copy(self):
        import torch
        from modules.sd_cpp_inpaint import Inpaint
        import json

        with self.assertRaisesRegex(sd_cpp.BackendError, 'fooocus_inpaint_head'):
            Inpaint.resolve(self.root, 'v2.6', False)
        self.assertEqual(Inpaint.resolve(self.root, 'None', True).mode, 'empty')
        head = torch.randn(320, 5, 3, 3)
        torch.save({'head': head}, self.root / 'fooocus_inpaint_head.pth')
        path = self.root / 'inpaint_v26.fooocus.patch'
        values = {}
        for key, shape in [('in.weight', (3, 2, 3, 3)), ('time.weight', (8, 2)), ('time.bias', (8,))]:
            limits = list(shape)
            limits[int(len(shape) > 1)] = 1
            q = torch.randint(0, 256, shape, dtype=torch.uint8)
            values['diffusion_model.' + key] = (q.float() if len(shape) == 1 else q,
                                              torch.randn(limits).half(), torch.randn(limits).half())
        torch.save(values, path)
        task = Inpaint.resolve(self.root, 'v2.6', True)
        self.assertEqual(task.mode, 'modify')
        self.assertEqual(Inpaint.resolve(self.root, 'v2.6', False, synthetic_refiner=False).mode, 'enhance')
        self.assertEqual(Inpaint.resolve(self.root, 'v2.6', True, synthetic_refiner=False).mode, 'replace')
        folder = self.root / 'stage'
        folder.mkdir()
        with patch.object(torch, 'load', wraps=torch.load) as load:
            task.prepare(folder)
        load.assert_any_call(str(path), weights_only=True, map_location='cpu', mmap=True)
        self.assertEqual({p.name for p in folder.iterdir()}, {'fooocus.index', 'fooocus.head'})
        np.testing.assert_array_equal(np.fromfile(folder / 'fooocus.head', '<f4'), head.numpy().ravel())
        index = json.loads((folder / 'fooocus.index').read_text())
        with path.open('rb') as raw:
            for key, tensors in values.items():
                for field, t in zip(('data', 'low', 'high'), tensors):
                    raw.seek(index['weights'][key][field])
                    self.assertEqual(raw.read(t.numel() * t.element_size()), t.numpy().tobytes())
        torch.save({'bad': ()}, path)
        with self.assertRaises(sd_cpp.BackendError):
            task.prepare(folder)

    @requires_cv2
    @requires_torch
    def test_extended_outpaint_reuses_original_worker_and_restores_protected_pixels(self):
        env, job, _ = self.worker_fixture()
        env['args_manager'].args.sd_cpp_inpaint = 'fooocus-cli.exe'
        env['modules'].config.path_inpaint = self.root
        job.renderer, job.input_image_checkbox, job.current_tab = sd_cpp.SD_CPP, True, 'inpaint'
        job.inpaint_engine = 'None'
        job.outpaint_selections = ['Left', 'Right']
        job.inpaint_strength = 1.
        image = np.broadcast_to(np.arange(128, dtype=np.uint8)[None, :, None], (96, 128, 3)).copy()
        job.inpaint_input_image = dict(image=image, mask=None)
        with patch('modules.inpaint_worker.fooocus_fill', side_effect=lambda x, m: x.copy()) as fill:
            edit = env['prepare_cpp_edit'](job)
        fill.assert_called_once()
        self.assertEqual(edit.strength, 1.)
        self.assertEqual(edit.fooocus.mode, 'detail')
        self.assertEqual(edit.original.shape, (96, 204, 3))
        self.assertTrue(np.all(edit.original[:, :38] == 0))
        self.assertTrue(np.all(edit.original[:, -38:] == 127))
        output = edit.finish(np.full_like(edit.image, 199))
        np.testing.assert_array_equal(output[:, 70:134], image[:, 32:96])
        request = edit.request(self.request)
        self.assertIn('fooocus=detail', request.arguments())
        job.inpaint_engine = 'v2.6'
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Missing local'):
            env['prepare_cpp_edit'](job)

    @requires_cv2
    @requires_torch
    def test_companion_outpaint_matches_sky_and_keeps_brush_and_corners(self):
        from modules.sd_cpp_inpaint import prepare_edit

        config = SimpleNamespace(path_inpaint=self.root, path_upscale_models=self.root)
        image = np.full((641, 853, 3), [140, 157, 178], np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[220:340, -80:] = 255
        edit = prepare_edit(image, mask, ['left', 'top', 'right', 'bottom'], .9, 1, False,
                            'None', config, Mock())
        generated = np.full_like(edit.original, [137, 166, 186])
        (top, bottom), (left, right) = edit.padding
        generated[top+220:top+340, -right-80:] = [190, 60, 75]
        result = edit.finish(generated)
        stroke = np.s_[top + 245:top + 315, -right - 70:-right]
        np.testing.assert_array_equal(result[stroke], generated[stroke])
        for corner in [result[:64, :64], result[:64, -64:], result[-64:, :64], result[-64:, -64:]]:
            self.assertLessEqual(np.abs(corner - image[0, 0].astype(int)).max(), 1)
        np.testing.assert_array_equal(result[top+32:-bottom-32, left+32:-right-112], image[32:-32, 32:-112])

    @requires_cv2
    @requires_torch
    def test_companion_outpaint_handles_partial_crop_and_plain_inpaint_unchanged(self):
        from modules.sd_cpp_inpaint import prepare_edit

        config = SimpleNamespace(path_inpaint=self.root, path_upscale_models=self.root)
        image = np.full((512, 2048, 3), 110, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        edit = prepare_edit(image, mask, ['right'], .8, .25, False, 'None', config, Mock())
        self.assertGreater(edit.area[2], 0)
        result = edit.finish(np.full_like(edit.image, [106, 119, 118]))
        self.assertLessEqual(np.abs(result.astype(int) - 110).max(), 1)
        mask[:, -100:] = 255
        edit = prepare_edit(image, mask, [], .8, .25, False, 'None', config, Mock())
        pixels = np.full_like(edit.image, 143)
        np.testing.assert_array_equal(edit.finish(pixels), edit.worker.post_process(pixels))

    def install_fixture_upscaler(self, model):
        from hashlib import sha256
        from modules import sd_cpp_downloads as downloads
        model.write_bytes(b'upscale')
        asset = replace(downloads.FOOOCUS_UPSCALER, size=7, sha256=sha256(b'upscale').hexdigest())
        fixture = patch.object(downloads, 'FOOOCUS_UPSCALER', asset)
        fixture.start()
        self.addCleanup(fixture.stop)

    @requires_cv2
    @requires_torch
    def test_companion_large_outpaint_local_upscale_and_fallback(self):
        from modules.sd_cpp_inpaint import prepare_edit

        config = SimpleNamespace(path_inpaint=self.root, path_upscale_models=self.root)
        image = np.full((1664, 2048, 3), 110, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        warn = Mock()
        args = (image, mask, ['right'], .9, 1, False, 'None', config, warn)
        model = self.root / 'fooocus_upscaler_s409985e5.bin'
        upscaler = Mock()
        with patch.dict(sys.modules, {'modules.upscaler': upscaler}):
            edit = prepare_edit(*args)
            self.assertIsNone(edit.detail_upscale)
            warn.assert_called_once()
            upscaler.perform_upscale.assert_not_called()
            self.install_fixture_upscaler(model)
            edit = prepare_edit(*args)
            pixels = np.full_like(edit.image, 110)
            upscaler.perform_upscale.return_value = np.full_like(edit.original, 110)
            upscaler.perform_upscale.return_value[:, -50:, :] = 160
            result = edit.finish(pixels)
            upscaler.perform_upscale.assert_called_once_with(pixels, model_filename=str(model))
            self.assertTrue(np.all(result[:, -50:] == 160))
            np.testing.assert_array_equal(result[:, :2016], image[:, :2016])
            warn.reset_mock()
            upscaler.perform_upscale.side_effect = RuntimeError('out of memory')
            self.assertTrue(np.all(edit.finish(pixels) == 110))
            warn.assert_called_once()

    @requires_cv2
    def test_companion_matches_scaled_color_transition_without_flattening_gradient(self):
        from modules.sd_cpp_images import _match_outpaint_edges

        x = np.arange(-256, 1296, dtype=np.float32)[None, :, None]
        y = np.arange(128)[:, None, None]
        sky = np.rint([140, 157, 178] - x * .025 + 2 * np.sin(y / 83)).astype(np.uint8)
        drift = np.clip((x + 15) / 50, 0, 1) * [-3, 9, 8]
        generated = np.rint(sky + drift).astype(np.uint8)
        _match_outpaint_edges(generated, sky, None, ((0, 0), (0, 1296)), 74, companion=True)
        error = np.abs(generated.astype(int) - sky)
        self.assertLess(error[:, 224:352].mean(), .5)
        self.assertLess(error[:, 352:].mean(), .5)

    @requires_cv2
    @requires_torch
    def test_large_companion_outpaint_generates_both_sides_against_source(self):
        from modules.sd_cpp_inpaint import prepare_edit

        config = SimpleNamespace(path_inpaint=self.root, path_upscale_models=self.root)
        for weight in ('fooocus_inpaint_head.pth', 'inpaint_v26.fooocus.patch'):
            (self.root / weight).touch()
        image = np.full((2048, 3072, 3), 115, np.uint8)
        image[:, 1536:] = 160
        image[:, 1152:1920] = 45
        mask = np.zeros(image.shape[:2], np.uint8)
        edit = prepare_edit(image, mask, ['left', 'right'], .9, .618, False, 'v2.6', config, Mock())
        self.assertTrue(edit.tiled)
        self.assertEqual(edit.tile_count, 2)
        base = replace(self.request, steps=30, loras=((self.root / 'style.safetensors', .8),))
        request = edit.request(base)
        seen = []

        def draw(current, index):
            current.arguments()
            self.assertEqual(index, len(seen))
            seen.append(current)
            self.assertEqual((current.fooocus.mode, current.steps, current.strength), ('edit', 30, .9))
            self.assertEqual((current.prompt, current.loras), (base.prompt, base.loras))
            self.assertEqual(current.width % 64, 0)
            self.assertGreater(current.height, 704)
            half = current.width // 2
            self.assertTrue(np.all(current.mask[:, :half] == (0 if index else 255)))
            self.assertTrue(np.all(current.mask[:, half:] == (255 if index else 0)))
            self.assertTrue(np.all(current.init_image == (160 if index else 115)))
            # A large new shape must survive, even when it has no fine texture.
            output = current.init_image.copy()
            output[:, -180:] = 90 if index else 115
            if not index:
                output[:, :180] = 180
            return output

        result = edit.render_tiles(request, draw, lambda: False)
        self.assertEqual(len({r.seed for r in seen}), 2)
        self.assertEqual(seen[0].seed, base.seed)
        left, right = edit.padding[1]
        self.assertEqual(result.shape, edit.original.shape)
        self.assertTrue(np.all(result[:, :40] == 180))
        self.assertTrue(np.all(result[:, -40:] == 90))
        np.testing.assert_array_equal(result[:, left + 32:-right - 32], image[:, 32:-32])
        first = Mock(return_value=request.init_image)
        with self.assertRaises(sd_cpp.Cancelled):
            edit.render_tiles(request, first, lambda: first.called)
        first.assert_called_once()
        mask[100:120, :100] = 255
        brush = prepare_edit(image, mask, ['left', 'right'], .9, .618, False, 'v2.6', config, Mock())
        self.assertFalse(brush.tiled)
        self.assertIsNotNone(brush.marked)

    def test_companion_side_geometry_and_exclusions(self):
        from modules.sd_cpp_inpaint import _side_crops

        for vertical in [True, False]:
            dim = (6912, 3240) if vertical else (3240, 6912)
            padding = ((1296, 1296), (0, 0))
            if not vertical:
                padding = padding[::-1]
            sides = list(_side_crops(dim, padding))
            self.assertEqual(len(sides), 2)
            labels = np.zeros(dim, np.uint8)
            for idx, (crop, margins) in enumerate(sides, 1):
                view = labels[crop] if vertical else labels[crop].T
                self.assertEqual(view.shape, (2592, 3240))
                before, after = margins[0 if vertical else 1]
                self.assertEqual(before + after, 1296)
                view[:before] = idx
                view[len(view) - after:] = idx
            ordered = labels if vertical else labels.T
            self.assertTrue(np.all(ordered[:1296] == 1))
            self.assertTrue(np.all(ordered[1296:-1296] == 0))
            self.assertTrue(np.all(ordered[-1296:] == 2))
        self.assertFalse(list(_side_crops((3240, 6912), ((600, 0), (0, 1296)))))
        self.assertFalse(list(_side_crops((512, 2048), ((0, 0), (0, 384)))))

    @requires_cv2
    @requires_torch
    def test_companion_preview_shows_each_actual_side_mask(self):
        env, job, _ = self.worker_fixture()
        env['args_manager'].args.sd_cpp_inpaint = 'fooocus-cli.exe'
        env['modules'].config.path_inpaint = self.root
        env['EarlyReturnException'] = type('EarlyReturnException', (Exception,), {})
        job.debugging_inpaint_preprocessor = True
        job.current_tab, job.inpaint_engine = 'inpaint', 'None'
        job.outpaint_selections = ['Top', 'Bottom']
        job.inpaint_input_image = dict(image=np.zeros((3072, 2048, 3), np.uint8), mask=None)
        with self.assertRaises(env['EarlyReturnException']):
            env['prepare_cpp_edit'](job)
        previews = env['yield_result'].call_args.args[1]
        self.assertEqual(len(previews), 6)
        for offset in [0, 3]:
            pixels, mask, original = previews[offset:offset+3]
            self.assertEqual(pixels.shape, mask.shape)
            self.assertEqual(original.shape[:2], (1842, 2048))
            self.assertTrue(np.all(mask[0] == (255 if offset == 0 else 0)))
            self.assertTrue(np.all(mask[-1] == (0 if offset == 0 else 255)))

    @requires_cv2
    @requires_torch
    def test_extended_enhance_uses_stage_engine_and_does_not_inherit_initial_mask(self):
        from modules import sd_cpp_enhance
        env, job, tasks = self.worker_fixture()
        del tasks[1:]
        env['args_manager'].args.sd_cpp_inpaint = 'fooocus-cli.exe'
        env['modules'].config.path_inpaint = self.root
        job.current_tab, job.renderer = 'enhance', sd_cpp.SD_CPP
        job.enhance_checkbox = job.input_image_checkbox = True
        job.enhance_input_image = np.full((100, 160, 3), 20, np.uint8)
        job.enhance_ctrls = [['face', 'smiling', '', 'sam3', '', 'vit_b', .2, .3, 2, True,
                             'None', .5, .618, 0, False, False]]
        job.enhance_uov_method = flags.subtle_variation
        mask = np.zeros((100, 160), np.uint8)
        mask[20:40, 20:40] = 255
        job.black_out_nsfw = False
        with patch.object(sd_cpp_enhance.Region, 'detect', return_value=([mask], False)), \
                patch.object(sd_cpp, 'render', side_effect=lambda _, r, *a, **kw: r.init_image) as render:
            env['run_generation'](job)
        masked, vary = render.call_args_list
        self.assertEqual(masked.args[0], 'fooocus-cli.exe')
        self.assertIn('fooocus=empty', masked.args[1].arguments())
        self.assertIsNone(vary.args[1].fooocus)
        self.assertIsNone(vary.args[1].mask)

    def test_edit_png_contract_and_local_vae(self):
        from PIL import Image

        folder = self.root / 'vae'
        folder.mkdir()
        vae = folder / 'vae.safetensors'
        save_file({key: np.ones(1, np.float32) for key in ('encoder.conv_in', 'decoder.conv_in')}, vae)
        self.assertEqual(sd_cpp.resolve_vae(vae.name, folder), vae.resolve())
        for name in ('../base model.safetensors', str(vae.resolve()), 'missing.safetensors'):
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp.resolve_vae(name, folder)
        pixels = np.full((80, 64, 3), 91, np.uint8)
        mask = np.zeros((80, 64), np.uint8)
        mask[2:10] = 255
        req = replace(self.request, init_image=pixels, mask=mask, strength=.5, vae=vae, prompt='')
        paths = []

        def verify(command, directory, cancelled, progress, steps, *_):
            paths.append(directory)
            self.assertEqual(steps, 4)
            self.assertEqual(command[command.index('--vae')+1], str(vae))
            self.assertEqual(command[command.index('--steps')+1], '8')
            self.assertEqual(command[command.index('--strength')+1], '0.4375')
            for flag, expected in (('--init-img', pixels), ('--mask', mask)):
                with Image.open(directory / command[command.index(flag)+1]) as image:
                    np.testing.assert_array_equal(np.array(image), expected)
            Image.fromarray(pixels).save(directory / 'image.png')

        with patch.object(sd_cpp, '_run', side_effect=verify):
            sd_cpp.render(sys.executable, req, lambda: False, Mock())
        self.assertFalse(paths[0].exists())
        for change in (dict(init_image=None), dict(mask=mask[:50]), dict(mask=mask*0),
                       dict(strength=float('nan')), dict(strength=0), dict(init_image=pixels.astype(float))):
            with self.assertRaises(sd_cpp.BackendError):
                replace(req, **change).arguments()

    @requires_cv2
    @requires_torch
    def test_inpaint_composites_only_requested_pixels_and_saves_original_dimensions(self):
        env, job, tasks = self.worker_fixture()
        job.renderer, job.input_image_checkbox, job.current_tab = sd_cpp.SD_CPP, True, 'inpaint'
        job.inpaint_additional_prompt = 'rose'
        job.black_out_nsfw = False
        image = np.full((129, 193, 3), 20, np.uint8)
        mask = np.zeros_like(image)
        mask[22:44, 44:66] = 255
        job.inpaint_input_image = dict(image=image, mask=mask)
        job.inpaint_advanced_masking_checkbox = True
        extra = np.zeros_like(mask)
        extra[90:112, 80:100] = 255
        job.inpaint_mask_image_upload = dict(image=extra, mask=np.zeros_like(extra))
        job.inpaint_erode_or_dilate = 1
        with patch.object(sd_cpp, 'render', side_effect=lambda _, r, *a, **kw: np.full_like(r.init_image, 245)) as render:
            env['run_generation'](job)
        self.assertEqual(env['prepare_prompt_tasks'].call_args.args[1], 'rose\ntree')
        self.assertEqual(render.call_count, 2)
        req = render.call_args.args[1]
        self.assertIn('--mask', req.arguments())
        self.assertEqual(req.strength, .5)
        self.assertEqual((req.height % 64, req.width % 64), (0, 0))
        _, h, results, _, _, w, _ = env['save_and_log'].call_args.args
        self.assertEqual((w, h), (193, 129))
        result = results[0]
        self.assertTrue(np.all(image == 20))
        self.assertTrue(np.all(result[30, 50] == 245) and np.all(result[100, 90] == 245))
        self.assertGreater(result[21, 44, 0], 20)
        self.assertTrue(np.all(result[:21] == 20))
        job.invert_mask_checkbox = True
        _, inverted = env['read_inpaint_input'](job)
        self.assertEqual((inverted[30, 50], inverted[0, 0]), (0, 255))

    @requires_cv2
    @requires_torch
    def test_small_inpaint_mask_retains_surroundings_and_initial_content(self):
        from modules import sd_cpp_images
        source = np.full((61, 93, 3), 34, np.uint8)
        mask = np.zeros(source.shape[:2], np.uint8)
        source[-1, -1] = 192
        mask[-1, -1] = 255
        edit = sd_cpp_images.inpaint(source, mask, 1, 0)
        self.assertEqual(edit.strength, .72)
        a, b, c, d = edit.area
        self.assertGreaterEqual(b - a, 17)
        self.assertGreaterEqual(d - c, 17)
        self.assertEqual(int(edit.mask[0, 0]), 0)
        self.assertGreater(int(edit.image[-1, -1, 0]), 160)
        result = edit.finish(np.full_like(edit.image, 140))
        np.testing.assert_array_equal(result[mask == 0], source[mask == 0])
        self.assertTrue((result[-1, -1] == 140).all())

        edit = sd_cpp_images.inpaint(source, mask, 1, 0, disable_initial=True)
        self.assertEqual(edit.strength, 1.)
        self.assertTrue((edit.image[-1, -1] == 127).all())
        # The diffusion mask extends beyond the cleared pixels for a natural join.
        first = np.flatnonzero(edit.mask[-1])[0]
        self.assertFalse((edit.image[-1, first] == 127).all())

    @requires_cv2
    @requires_torch
    def test_inpaint_compensates_shared_vae_cast_without_changing_protected_pixels(self):
        from modules import sd_cpp_images

        image = np.full((1024, 1024, 3), 110, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[300:600, 300:600] = 255
        edit = sd_cpp_images.inpaint(image, mask, .6, 1)
        decoded = np.full_like(edit.image, [118, 107, 130])
        decoded[400:500, 400:500] = [143, 132, 155]
        output = edit.finish(decoded)
        self.assertTrue((output[420:480, 420:480] == 135).all())
        np.testing.assert_array_equal(output[mask == 0], image[mask == 0])

    @requires_cv2
    def test_large_outpaint_renders_only_affected_regions_with_context(self):
        from modules import sd_cpp_images

        selection = np.zeros((3240, 6912), np.uint8)
        selection[:, :1344] = selection[:, -1344:] = 1
        regions = sd_cpp_images._outpaint_regions(selection, ((0, 0), (1296, 1296)))
        self.assertEqual(len(regions), 4)
        for y, x, h, w in regions:
            crop = selection[y:y+h, x:x+w]
            self.assertTrue(crop.any() and not crop.all())

        image = np.full((1800, 1600, 3), 80, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        edit = sd_cpp_images.outpaint(image, mask, ['left', 'right'], .7)
        request = edit.request(self.request)
        self.assertTrue(edit.tiled)
        seeds = set()

        def draw(req, index):
            self.assertIn('--mask', req.arguments())
            self.assertTrue(req.mask.any() and not req.mask.all())
            seeds.add(req.seed)
            return np.full_like(req.init_image, 200)

        output = edit.render_tiles(request, draw, lambda: False)
        self.assertEqual(len(seeds), edit.tile_count)
        self.assertEqual(output.shape, (1800, 2560, 3))
        self.assertTrue((output[:, 512:-512] == 80).all())
        self.assertTrue((output[:, (0, -1)] == 200).all())
        with self.assertRaises(sd_cpp.Cancelled):
            edit.render_tiles(request, draw, lambda: True)

    @requires_cv2
    def test_outpaint_detects_displaced_color_seam_without_flattening_textures(self):
        from modules import sd_cpp_images

        # A long step lies 190 pixels away from the join in a 1296 px extension.
        edge = 1296
        band = np.full((1500, 384, 3), 115, np.uint8)
        band[:edge - 190] = [139, 128, 112]
        band[:, ::2] += 6
        sd_cpp_images._level_outer_step(band, edge, 0, band.shape[1], 32)
        self.assertTrue((band[:, ::2] == 121).all())
        self.assertTrue((band[:, 1::2] == 115).all())
        # A narrow, high-contrast building is not a full-width color seam.
        band[:edge - 190, :50] = [186, 36, 124]
        before = band.copy()
        sd_cpp_images._level_outer_step(band, edge, 0, band.shape[1], 32)
        np.testing.assert_array_equal(band, before)

    @requires_cv2
    @requires_torch
    def test_outpaint_all_sides_keep_center_with_odd_dimensions(self):
        env, job, _ = self.worker_fixture()
        job.current_tab = 'inpaint'
        original = np.full((101, 153, 3), 21, np.uint8)
        job.inpaint_input_image = dict(image=original, mask=None)
        with self.assertRaisesRegex(sd_cpp.BackendError, 'mask'):
            env['prepare_cpp_edit'](job)
        job.outpaint_selections = ['Left', 'Right', 'Top', 'Bottom']
        job.inpaint_disable_initial_latent = True
        job.inpaint_strength = 1.
        edit = env['prepare_cpp_edit'](job)
        self.assertEqual(edit.strength, .70)
        self.assertEqual(edit.mode, 'Outpaint')
        result = edit.finish(np.full_like(edit.image, 199))
        self.assertEqual(result.shape, (161, 243, 3))
        np.testing.assert_array_equal(result[33:128, 48:195], original[3:-3, 3:-3])
        self.assertGreater(result[30, 80, 0], 21)
        self.assertLess(result[30, 80, 0], 199)
        self.assertTrue(np.all(result[0] == 199))
        self.assertTrue(np.all(result[:, -1] == 199))

    @requires_cv2
    def test_outpaint_fades_color_steps_at_each_join_including_corners(self):
        from modules import sd_cpp_images

        h, w = 512, 625
        image = np.full((h, w, 3), 120, np.uint8)
        mask = np.zeros((h, w), np.uint8)
        for directions in (['top'], ['right'], ['bottom', 'left'], ['left', 'top', 'bottom', 'right']):
            with self.subTest(directions=directions):
                edit = sd_cpp_images.outpaint(image, mask, directions, 1.)
                outside = np.pad(mask, edit.padding, constant_values=1).astype(bool)
                output = edit.original.copy()
                output[outside] = [147, 104, 161]
                result = edit.finish(output)
                for axis in (0, 1):
                    jumps = np.abs(np.diff(result.astype(np.int16), axis=axis))
                    self.assertLessEqual(jumps.max(), 3)
                self.assertTrue(np.all(result[edit.alpha == 0] == 120))
                # The same cast should not reappear farther out in the extension.
                for direction in directions:
                    edge = {'top': result[0], 'bottom': result[-1],
                            'left': result[:, 0], 'right': result[:, -1]}[direction]
                    self.assertLessEqual(np.abs(edge[:, :2].astype(int) - 120).max(), 1)
                    self.assertLess(np.abs(edge[:, 2].astype(int) - 120).max(), 20)

    @requires_cv2
    def test_outpaint_matches_a_gradual_cast_across_the_extension_and_keeps_sky_gradient(self):
        from modules import sd_cpp_images

        h, w = 512, 640
        top = int(h * .3)
        y = np.arange(-top, h, dtype=np.float32)[:, None, None]
        x = np.arange(w, dtype=np.float32)[None, :, None]
        sky = np.rint([90, 120, 157] + y * .08 + 6 * np.sin(x / 70)).astype(np.uint8)
        edit = sd_cpp_images.outpaint(sky[top:], np.zeros((h, w), np.uint8), ['top'], .7)
        cast = np.clip(.5 - y / 12, 0, 1) * [14, -8, 21]
        generated = np.rint(sky + cast).astype(np.uint8)
        result = edit.finish(generated)
        error = np.abs(result.astype(np.int16) - sky)
        self.assertLess(error[:top].mean(), 1.)
        self.assertLess(error[top - 8:top + 8].mean(), 1.)
        np.testing.assert_array_equal(result[top + edit.overlap:], sky[top + edit.overlap:])

    @requires_cv2
    def test_outpaint_does_not_spread_a_thin_line_of_color_to_the_far_edge(self):
        from modules import sd_cpp_images

        image = np.full((400, 500, 3), 110, np.uint8)
        edit = sd_cpp_images.outpaint(image, np.zeros(image.shape[:2], np.uint8), ['top'], .7)
        painted = edit.original.copy()
        painted[120 - edit.overlap] = [180, 90, 65]
        np.testing.assert_array_equal(edit.finish(painted), painted)

    @requires_cv2
    def test_outpaint_corrects_local_casts_preserving_texture_and_painted_regions(self):
        from modules import sd_cpp_images

        image = np.full((400, 501, 3), 120, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[:32, 215:285] = 255
        edit = sd_cpp_images.outpaint(image, mask, ['top'], .7)
        border = 120
        generated = edit.original.copy()
        generated[:, :200] = [155, 110, 125]
        generated[:, 300:] = [100, 140, 113]
        generated[:, 215:285] = 200
        generated[:, 1::2, 0] += 12
        result = edit.finish(generated)
        self.assertTrue(np.all(result[border, 100:150, 1:] == 120))
        self.assertTrue(np.all(result[border, 350:400, 1:] == 120))
        self.assertGreaterEqual(int(result[border, 101, 0]) - int(result[border, 100, 0]), 10)
        np.testing.assert_array_equal(result[border:border + 20, 230:270],
                                      generated[border:border + 20, 230:270])
        np.testing.assert_array_equal(result[border + 40:], image[40:])
        # The CLI's hard mask ends behind fully preserved original pixels.
        hidden_row = border + edit.overlap + 1
        self.assertEqual(edit.alpha[hidden_row, 0], 0)
        work_row = int(hidden_row * edit.mask.shape[0] / edit.original.shape[0])
        self.assertEqual(edit.mask[work_row, 0], 255)

    @requires_cv2
    def test_outpaint_uses_reflected_context_and_skips_styles_for_empty_prompt(self):
        env, job, tasks = self.worker_fixture()
        job.renderer, job.input_image_checkbox, job.current_tab = sd_cpp.SD_CPP, True, 'inpaint'
        job.prompt = ''
        job.style_selections = ['Fooocus Photograph']
        job.inpaint_strength = 1.
        job.outpaint_selections = ['Left']
        job.black_out_nsfw = False
        # A horizontal gradient exposes both stretched-edge and neutral-fill initialization.
        ramp = np.arange(200, dtype=np.uint8)[None, :, None] + 30
        image = np.broadcast_to(ramp, (120, 200, 3)).copy()
        job.inpaint_input_image = dict(image=image, mask=None)
        tasks[:] = [dict(tasks[0], positive=[''], styles=job.style_selections.copy())]
        with patch.object(sd_cpp, 'render', side_effect=lambda _, req, *a, **k: req.init_image) as render:
            env['run_generation'](job)
        self.assertFalse(env['prepare_prompt_tasks'].call_args.args[-1])
        self.assertEqual(tasks[0]['styles'], [])
        req = render.call_args.args[1]
        self.assertEqual(req.strength, .70)
        self.assertEqual(req.prompt, '')
        self.assertGreater(req.init_image[req.height // 2, 0, 0], 65)
        self.assertEqual(req.mask[req.height // 2, 0], 255)
        self.assertEqual(req.mask[req.height // 2, -1], 0)
        result = env['save_and_log'].call_args.args[2][0]
        self.assertEqual(result.shape, (120, 260, 3))
        np.testing.assert_array_equal(result[:, 64:], image[:, 4:])

    @requires_cv2
    def test_variation_upscale_and_tiled_detail(self):
        env, job, _ = self.worker_fixture()
        job.current_tab = 'uov'
        job.uov_input_image = np.full((513, 641, 3), 72, np.uint8)
        for method, strength in ((flags.subtle_variation, .5), (flags.strong_variation, .85),
                                 (flags.upscale_15, .382), (flags.upscale_2, .382)):
            job.uov_method = method
            edit = env['prepare_cpp_edit'](job)
            req = edit.request(self.request)
            self.assertEqual(req.strength, strength)
            self.assertNotIn('--mask', req.arguments())
            self.assertEqual('--vae-tiling' in req.arguments(), 'Upscale' in method)
            self.assertEqual(edit.finish(req.init_image).shape[:2], edit.output_shape)
        job.uov_method = flags.upscale_fast
        with self.assertRaisesRegex(sd_cpp.BackendError, 'fooocus_upscaler'):
            env['prepare_cpp_edit'](job)
        job.uov_method = flags.upscale_tiled_detail
        edit = env['prepare_cpp_edit'](job)
        seeds = []

        def draw(req, index):
            self.assertEqual(index, len(seeds))
            seeds.append(req.seed)
            self.assertEqual(req.init_image.shape, (1024, 1024, 3))
            return req.init_image

        result = edit.render_tiles(edit.request(self.request), draw, lambda: False)
        self.assertEqual(len(set(seeds)), edit.tile_count)
        self.assertGreater(edit.tile_count, 1)
        self.assertEqual(result.shape, (1026, 1282, 3))
        self.assertTrue(np.all(np.abs(result.astype(float) - 72) <= 1))
        with self.assertRaises(sd_cpp.Cancelled):
            edit.render_tiles(edit.request(self.request), draw, lambda: True)

    @requires_cv2
    @requires_torch
    def test_enhance_upload_runs_objects_sequentially_then_variation(self):
        from modules import sd_cpp_enhance
        env, job, tasks = self.worker_fixture()
        job.current_tab, job.renderer = 'enhance', sd_cpp.SD_CPP
        job.enhance_checkbox = job.input_image_checkbox = job.save_final_enhanced_image_only = True
        job.enhance_input_image = np.full((100, 160, 3), 20, np.uint8)
        job.black_out_nsfw = False
        job.enhance_ctrls = [['face', 'smiling', '', 'sam3', '', 'vit_b', .2, .3, 2, False,
                              'None', .5, .15, 0, False, True]]
        job.enhance_uov_method = flags.subtle_variation
        a = np.zeros((100, 160), np.uint8)
        b = a.copy()
        a[25:50, 20:40] = 255
        b[50:75, 110:130] = 255
        del tasks[1:]
        env['prepare_prompt_tasks'].side_effect = lambda *a, **k: ([dict(tasks[0], positive=[a[1]])], [], True)
        with patch.object(sd_cpp_enhance.Region, 'detect', return_value=([a, b], True)), \
                patch.object(sd_cpp, 'render', side_effect=lambda _, r, *a, **kw: np.full_like(r.init_image, 185)) as render:
            env['run_generation'](job)
        self.assertEqual(render.call_count, 3)
        self.assertEqual([call.args[1].prompt for call in render.call_args_list], ['smiling', 'smiling', 'tree'])
        saved = env['save_and_log'].call_args_list
        self.assertEqual([c.kwargs['persist_image'] for c in saved], [False, True])
        self.assertEqual(saved[0].args[3]['enhance_object_count'], 2)
        combined = saved[0].args[2][0]
        self.assertTrue(np.all(combined[35, 30] == 185) and np.all(combined[60, 120] == 185))
        self.assertTrue(np.all(combined[0, 0] == 20))
        self.assertTrue(all(call.kwargs['preview'] is not None for call in render.call_args_list))
        env['args_manager'].args.sam3_url = 'http://example.org'
        with self.assertRaisesRegex(sd_cpp.BackendError, 'loopback'):
            env['run_generation'](job)

    def test_local_performance_presets_and_preview_filter(self):
        for mode, sampler in [(flags.Performance.LIGHTNING, 'euler'), (flags.Performance.EXTREME_SPEED, 'lcm')]:
            env, job, tasks = self.worker_fixture()
            job.renderer = sd_cpp.SD_CPP
            job.performance_selection = mode
            job.steps, job.overwrite_step = mode.steps(), -1
            path = self.adapter(mode.lora_filename())
            env['prepare_prompt_tasks'].side_effect = lambda *a: (tasks, job.performance_loras, True)
            with patch.object(sd_cpp, 'render', return_value='pixels') as render:
                env['run_generation'](job)
            req = render.call_args.args[1]
            self.assertEqual((req.sampler, req.steps, req.cfg), (sampler, mode.steps(), 1))
            self.assertEqual(req.loras, ((path, 1.),))
            self.assertIsNone(render.call_args.kwargs['preview'])

    def test_preview_ignores_partial_png_and_duplicate_frame(self):
        from PIL import Image
        path = self.root / 'preview-000.png'
        path.write_bytes(b'partial')
        self.assertEqual(list(sd_cpp._read_previews(self.root, 0, 4)), [])
        Image.new('RGB', (1024, 512)).save(path)
        [(step, pixels)] = sd_cpp._read_previews(self.root, 0, 4)
        self.assertEqual(step, 1)
        self.assertEqual(pixels.shape, (384, 768, 3))
        (self.root / 'preview-001.png').write_bytes(b'broken')
        Image.new('L', (8, 8)).save(self.root / 'preview-003.png')
        [(step, pixels)] = sd_cpp._read_previews(self.root, step, 4)
        self.assertEqual(step, 4)
        self.assertEqual(pixels.shape, (8, 8, 3))

    def test_preview_drains_all_completed_frames_before_returning(self):
        from PIL import Image
        frames, progress = [], Mock()

        def instant_cli(command, cwd, **kwargs):
            self.assertEqual(command[-6:], ['--preview', 'proj', '--preview-path', 'preview-%03d.png',
                                            '--preview-interval', '1'])
            for index in reversed(range(4)):
                Image.new('L', (8, 8), index).save(cwd / (command[-3] % index))
            kwargs['stdout'].write(b'3/4 4/4')
            kwargs['stdout'].flush()
            Image.new('RGB', (64, 80)).save(cwd / 'image.png')
            return Mock(returncode=0, **{'poll.return_value': 0})

        with patch.object(subprocess, 'Popen', side_effect=instant_cli):
            sd_cpp.render(sys.executable, self.request, lambda: False, progress,
                          preview=lambda step, pixels: frames.append((step, pixels[0, 0, 0])))
        self.assertEqual(frames, [(1, 0), (2, 1), (3, 2), (4, 3)])
        progress.assert_not_called()

    def test_preview_missing_preserves_progress_and_lora_warning(self):
        progress, preview = Mock(), Mock()
        warning = sd_cpp._run([sys.executable, '-c', "print('1/4 4/4 [W] incompatible LoRA tensors')",
                               '--lora-model-dir', '.'], self.root, lambda: False, progress, 4, 15, preview=preview)
        preview.assert_not_called()
        self.assertEqual([call.args[0] for call in progress.call_args_list], [1, 4])
        self.assertIn('LoRA', warning)
        self.assertIn('previews', warning)

    def test_cpp_times_come_from_cli_and_ignore_tile_rates_and_prompts(self):
        import io
        log = io.BytesIO(b'[I] encode_prompt completed in 1.25 s --- executor.cpp:22\n'
                         b'[I] encode_prompt completed in 0.25 s --- executor.cpp:22\n'
                         b'[I] sampling started: method=dpm++2m_sde_bt, steps=4\n'
                         b'\r  |=>  | 1/4 - 2.45s/it'
                         b'\r  |==> | 3/4 - 1.21s/it\r  |====| 4/4 -  2.00it/s\x1b[K\r\n'
                         b'[I] sample completed in 5.12 s --- executor.cpp:22\n'
                         b'\r  |====| 4/4 -  3.14s/it\x1b[K\r\n'
                         b'[I] vae_decode completed in 10.02 s --- executor.cpp:22\n'
                         b'[I] private prompt text\n')
        times = {}
        with patch('builtins.print') as output:
            sd_cpp._report_timings(log, 4, times.__setitem__)
        self.assertEqual(times, {'sd_cpp_encode_prompt': 1.5, 'sd_cpp_sample': 5.12, 'sd_cpp_vae_decode': 10.02})
        self.assertIn('last sampling step~0.50s', output.call_args.args[1])
        self.assertIn('first sampling step~2.45s', output.call_args.args[1])
        self.assertIn('steps 2-4 avg~0.890s', output.call_args.args[1])
        self.assertNotIn('private', str(output.call_args))

    def test_ucache_reports_actual_reuse(self):
        import io
        for message, count in [('completed without skipping steps', '0'), ('skipped 8/30 steps', '8/30')]:
            log = io.BytesIO(f'[I] UCache {message} --- sample-cache.cpp:380\n'.encode())
            with patch('builtins.print') as output:
                sd_cpp._report_timings(log, 30, None)
            self.assertIn(f'UCache skipped {count} steps.', ' '.join(output.call_args.args))

    def test_cpp_comparison_reports_only_confirmed_optimizations_and_converts_ms(self):
        import io
        for enabled in (False, True):
            data = b'[I] encode_prompt completed in 750.00 ms --- executor.cpp:22\n'
            if enabled:
                data += (b'[I] using mmap for private path\n'
                         b'[V] batching compatible positive and negative UNet branches --- predictor.cpp:546\n')
            times = {}
            with patch('builtins.print') as output:
                sd_cpp._report_timings(io.BytesIO(data), 30, times.__setitem__, trace_cfg=True, mmap=True)
            self.assertEqual(times, {'sd_cpp_encode_prompt': .75})
            state = 'active' if enabled else 'not confirmed'
            output.assert_any_call('[sd-cli] Batched CFG:', state, flush=True)
            output.assert_any_call('[sd-cli] mmap:', state, flush=True)
            self.assertNotIn('private', str(output.call_args_list))

    def test_cpp_tiled_vae_is_optional_and_keeps_upscale_defaults(self):
        for enabled in (False, True):
            env, job, tasks = self.worker_fixture()
            job.renderer, job.cpp_tiled_vae = sd_cpp.SD_CPP, enabled
            with patch.object(sd_cpp, 'render', return_value='pixels') as render:
                env['run_generation'](job)
            req = render.call_args.args[1]
            self.assertEqual(req.vae_tiling, enabled)
            self.assertEqual(tasks[0].get('cpp_tiled_vae', False), enabled)
            self.assertEqual('--vae-tiling' in req.arguments(), enabled)
            self.assertEqual('640x640' in req.arguments(), enabled)
            self.assertIs(render.call_args.kwargs['record_stage'], env['performance_metrics'].record_stage)
        edit = replace(req, init_image=np.zeros((80, 64, 3), np.uint8))
        self.assertIn('--vae-tiling', edit.arguments())
        self.assertNotIn('--vae-tile-size', edit.arguments())

    def test_cpp_ucache_only_applies_to_opted_in_long_text_jobs(self):
        for enabled, steps, active in ((False, 30, False), (True, 4, False), (True, 30, True)):
            env, job, tasks = self.worker_fixture()
            job.renderer, job.cpp_ucache, job.overwrite_step = sd_cpp.SD_CPP, enabled, steps
            with patch.object(sd_cpp, 'render', return_value='pixels') as render:
                env['run_generation'](job)
            req = render.call_args.args[1]
            self.assertEqual(req.steps, steps)
            self.assertEqual(req.ucache, active)
            self.assertEqual(tasks[0].get('cpp_ucache', False), active)
            self.assertEqual('--cache-mode' in req.arguments(), active)
            if active:
                self.assertIn('ucache', req.arguments())
                self.assertIn('threshold=0.25,start=0.2,end=0.8', req.arguments())
                with self.assertRaisesRegex(sd_cpp.BackendError, 'UCache'):
                    replace(req, init_image=np.zeros((80, 64, 3), np.uint8)).arguments()

    def test_worker_preview_opt_out_and_filter_take_precedence(self):
        for disable, censor, default in ((False, False, False), (True, False, False),
                                         (False, True, False), (False, False, True)):
            env, job, _ = self.worker_fixture()
            job.disable_preview, job.black_out_nsfw = disable, censor
            env['modules'].config.default_black_out_nsfw = default
            with patch.object(sd_cpp, 'render', return_value='pixels') as render:
                env['render_cpp_pass'](job, 'sd-cli', self.request, None, 0, 100, 'test')
            self.assertEqual(render.call_args.kwargs['preview'] is None, disable or censor or default)

    def test_skip_before_start_avoids_first_render(self):
        env, job, tasks = self.worker_fixture()
        job.renderer, job.last_stop = sd_cpp.SD_CPP, 'skip'
        with patch.object(sd_cpp, 'render', return_value='pixels') as render:
            env['run_generation'](job)
        render.assert_called_once()
        self.assertEqual(render.call_args.args[1].seed, tasks[1]['task_seed'])
        self.assertFalse(job.last_stop)
        self.assertTrue(job.interrupted)

    @requires_cv2
    def test_small_upscale_saves_at_requested_factor(self):
        env, job, _ = self.worker_fixture()
        job.current_tab = 'uov'
        job.uov_input_image = np.full((164, 220, 3), 90, np.uint8)
        for method, expected in ((flags.upscale_15, (246, 330)), (flags.upscale_2, (328, 440))):
            job.uov_method = method
            edit = env['prepare_cpp_edit'](job)
            self.assertEqual(edit.output_shape, expected)
            self.assertEqual(edit.finish(edit.image).shape[:2], expected)

    @requires_cv2
    def test_fast_uses_only_existing_upscaler_and_no_diffusion(self):
        env, job, tasks = self.worker_fixture()
        job.renderer, job.current_tab, job.input_image_checkbox = sd_cpp.SD_CPP, 'uov', True
        job.uov_method = flags.upscale_fast
        job.uov_input_image = np.zeros((512, 512, 3), np.uint8)
        job.black_out_nsfw = False
        del tasks[1:]
        model = self.root / 'fooocus_upscaler_s409985e5.bin'
        self.install_fixture_upscaler(model)
        upscaler = Mock()
        upscaler.perform_upscale.return_value = job.uov_input_image
        with patch.dict(sys.modules, {'modules.upscaler': upscaler}), patch.object(sd_cpp, 'render') as render:
            env['run_generation'](job)
        render.assert_not_called()
        self.assertEqual(upscaler.perform_upscale.call_args.kwargs['model_filename'], str(model))
        self.assertEqual(env['save_and_log'].call_args.args[2][0].shape, (1024, 1024, 3))
        self.assertEqual(tasks[0]['sampling_steps'], 0)

    def test_empty_cpp_prompt_skips_expansion_model(self):
        env, job, tasks = self.worker_fixture()
        for task in tasks:
            task['task_prompt'] = ''
        for name in ('config.json', 'positive.txt', 'pytorch_model.bin'):
            (self.root / name).touch()
        env['pipeline'].final_expansion = None
        expansion = Mock()
        with patch.dict(sys.modules, {'extras.expansion': expansion}):
            env['expand_cpp_prompts'](job, tasks)
        expansion.FooocusExpansion.assert_not_called()
        job.warn.assert_not_called()

    def test_expansion_uses_local_files_and_seed(self):
        env, job, tasks = self.worker_fixture()
        job.renderer, job.style_selections = sd_cpp.SD_CPP, ['Fooocus V2']
        for task in tasks:
            task['task_prompt'] = 'tree'
        for name in ('config.json', 'positive.txt', 'pytorch_model.bin'):
            (self.root / name).touch()
        env['pipeline'].final_expansion.side_effect = lambda text, seed: f'{text} {seed}'
        with patch.dict(sys.modules, {'extras.expansion': Mock()}), patch.object(sd_cpp, 'render') as render:
            env['run_generation'](job)
        self.assertEqual(render.call_args.args[1].prompt, 'tree\ntree 43')
        self.assertTrue(env['save_and_log'].call_args.args[4])

    def test_worker_selects_only_requested_renderer_and_handles_skip(self):
        env, job, tasks = self.worker_fixture()
        run = env['run_generation']
        run(job)
        env['handler'].assert_called_once_with(job)
        job.renderer = sd_cpp.SD_CPP
        job.input_image_checkbox = True
        with self.assertRaises(sd_cpp.BackendError):
            run(job)
        env['pipeline'].release_models.assert_not_called()
        job.input_image_checkbox = False

        def skip_first(cli, request, cancelled, *args, **kwargs):
            if request.seed == 42:
                job.last_stop = 'skip'
                self.assertTrue(cancelled())
                raise sd_cpp.Cancelled()
            return 'pixels'

        with patch.object(sd_cpp, 'render', side_effect=skip_first) as render:
            run(job)
        self.assertEqual([call.args[1].seed for call in render.call_args_list], [42, 43])
        env['pipeline'].release_models.assert_called_once()
        env['default_censor'].assert_called_once_with(['pixels'])
        env['save_and_log'].assert_called_once_with(job, 80, ['checked'], tasks[1], False, 64, [])
        self.assertEqual(tasks[1]['renderer'], sd_cpp.SD_CPP)
        self.assertEqual(tasks[1]['sampling_steps'], 4)
        self.assertEqual(env['handler'].call_count, 1)
        self.assertFalse(job.last_stop)
        self.assertTrue(job.interrupted)

    def test_seedvr_enhance_is_cpp_only_even_on_generated_sources(self):
        env, job, _ = self.worker_fixture()
        job.current_tab, job.enhance_checkbox = 'uov', True
        job.enhance_uov_method = flags.upscale_seedvr
        for job.renderer in (sd_cpp.NATIVE, sd_cpp.ADVANCED):
            for job.input_image_checkbox in (False, True):
                with self.assertRaisesRegex(sd_cpp.BackendError, 'SeedVR2'):
                    env['run_generation'](job)
        env['handler'].assert_not_called()
        env['pipeline'].release_models.assert_not_called()
        job.renderer, job.enhance_checkbox = sd_cpp.NATIVE, False
        job.input_image_checkbox, job.uov_method = False, flags.upscale_seedvr
        env['run_generation'](job)
        env['handler'].assert_called_once_with(job)

    def test_enhance_direct_assets_are_checked_before_the_first_render(self):
        from modules import sd_cpp_downloads as downloads
        env, job, _ = self.worker_fixture()
        job.renderer, job.enhance_checkbox = sd_cpp.SD_CPP, True
        # The pixel module imports OpenCV, but no pixels should be processed here.
        with (patch.dict(sys.modules, {} if find_spec('cv2') else {'cv2': SimpleNamespace()}),
              patch.object(downloads, 'seedvr_location', return_value=(None, None)),
              patch.object(downloads, 'installed_upscaler', return_value=None),
              patch.object(sd_cpp, 'render') as render):
            for method, error in ((flags.upscale_seedvr, 'SeedVR2'), (flags.upscale_fast, 'Fooocus Upscaler')):
                job.enhance_uov_method = method.casefold()
                with self.assertRaisesRegex(sd_cpp.BackendError, error):
                    env['run_generation'](job)
            render.assert_not_called()
            env['pipeline'].release_models.assert_not_called()
            env['prepare_prompt_tasks'].assert_not_called()

    def test_variation_only_enhance_reuses_source_context_without_speed_changes(self):
        from modules.sd_cpp_session import prepare
        env, job, tasks = self.worker_fixture()
        job.renderer, job.enhance_checkbox, job.black_out_nsfw = sd_cpp.SD_CPP, True, False
        job.enhance_uov_method = flags.subtle_variation
        job.overwrite_step, job.image_number = -1, 1
        pixels = np.zeros((1024, 1024, 3), np.uint8)
        env['prepare_prompt_tasks'].side_effect = lambda *a, **kw: ([dict(tasks[0])], [], True)
        with (patch.dict(sys.modules, {} if find_spec('cv2') else {'cv2': SimpleNamespace()}),
              patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_SPEED='sage-spectrum'),
              patch.object(sd_cpp.session, 'release') as release,
              patch.object(sd_cpp, 'render', return_value=pixels) as render):
            env['run_generation'](job)
            release.assert_not_called()
            base, variation = [call.args[1] for call in render.call_args_list]
            self.assertIsNone(base.init_image)
            self.assertIsNotNone(variation.init_image)
            for request in (base, variation):
                self.assertTrue(request.can_reuse)
                self.assertIsNone(request.speed_mode)
            self.assertEqual(prepare(self.path, base, True, True)[0], prepare(self.path, variation, True, True)[0])
            job.input_image_checkbox, job.current_tab, job.enhance_input_image = True, 'enhance', pixels
            for safety in (False, True):
                job.black_out_nsfw = safety
                env['default_censor'].return_value = [pixels]
                render.reset_mock()
                release.reset_mock()
                env['run_generation'](job)
                self.assertEqual(render.call_count, 1)
                self.assertEqual(render.call_args.args[1].can_reuse, not safety)
                self.assertEqual(release.called, safety)
        job.enhance_ctrls = [['face']]
        self.assertFalse(sd_cpp.variation_only(job))
        job.enhance_ctrls, job.enhance_uov_method = [], flags.upscale_2
        self.assertFalse(sd_cpp.variation_only(job))

    def test_missing_base_model_stops_before_loading_or_rendering(self):
        env, job, _ = self.worker_fixture()
        job.base_model_name = None
        for job.renderer in (sd_cpp.NATIVE, sd_cpp.SD_CPP, sd_cpp.COMPARE):
            with self.assertRaisesRegex(sd_cpp.BackendError, 'Select a base model'):
                env['run_generation'](job)
        env['handler'].assert_not_called()
        env['pipeline'].release_models.assert_not_called()

    def test_compare_allows_explicit_ucache_on_cpp_pass_only(self):
        env, job, tasks = self.worker_fixture()
        job.renderer, job.cpp_ucache, job.overwrite_step = sd_cpp.COMPARE, True, 30
        del tasks[1:]
        env['handler'].side_effect = lambda task, **_: task.results.append('native.png')
        with patch.object(sd_cpp, 'render', return_value='pixels') as render:
            env['run_generation'](job)
        env['handler'].assert_called_once()
        self.assertIn('ucache', render.call_args.args[1].arguments())
        env['performance_metrics'].record_counter.assert_called_once_with('cpp_ucache_enabled')

    def test_comparison_reuses_one_prompt_and_releases_native_model_before_cli(self):
        env, job, tasks = self.worker_fixture()
        job.renderer = sd_cpp.COMPARE
        job.cpp_tiled_vae = True
        job.style_selections = ['Fooocus V2', 'Random Style']
        job.warn = Mock()
        del tasks[1:]
        path = self.adapter('style.safetensors')
        selected = [(path.name, .65)]
        env['prepare_prompt_tasks'].return_value = (tasks, selected, True)
        events = []

        def native(task, prepared_prompts):
            self.assertEqual(task.image_number, 1)
            self.assertEqual(task.style_selections, ['Random Style'])
            self.assertEqual(task.adaptive_cfg, task.cfg_scale)
            self.assertEqual(task.sharpness, 0)
            self.assertIs(prepared_prompts[0], tasks)
            self.assertEqual(prepared_prompts[1], selected)
            self.assertEqual(tasks[0]['renderer'], sd_cpp.NATIVE)
            task.results = ['first.png']
            events.append(task.renderer)

        def cli(executable, request, *args, **kwargs):
            self.assertEqual((request.prompt, request.negative, request.seed), ('tree', 'fog', 42))
            self.assertIn('--verbose', request.arguments())
            self.assertIsNone(kwargs['preview'])
            self.assertFalse(request.ucache)
            self.assertTrue(request.vae_tiling)
            self.assertEqual(request.loras, ((path, .65),))
            events.append(job.renderer)
            return 'pixels'

        env['handler'].side_effect = native
        env['pipeline'].release_models.side_effect = lambda: events.append('release')
        with patch.object(sd_cpp, 'render', side_effect=cli):
            env['run_generation'](job)
        self.assertEqual(events, ['release', sd_cpp.NATIVE, 'release', sd_cpp.SD_CPP])
        self.assertEqual([name for name, seconds in job.comparison_times], [sd_cpp.NATIVE, sd_cpp.SD_CPP])
        env['prepare_prompt_tasks'].assert_called_once()
        self.assertEqual(env['performance_metrics'].begin_generation.call_count, 2)
        env['performance_metrics'].finish_generation.assert_called_once_with('complete')
        self.assertEqual(env['performance_metrics'].update_workload.call_args.kwargs['loras'], [[path.name, .65]])
        self.assertEqual(env['save_and_log'].call_args.args[-1], selected)
        self.assertEqual(tasks[0]['renderer'], sd_cpp.SD_CPP)

    def test_comparison_rejects_bad_options_before_native_and_honors_stop(self):
        env, job, _ = self.worker_fixture()
        job.renderer = sd_cpp.COMPARE
        job.sampler_name = 'unsupported'
        with self.assertRaises(sd_cpp.BackendError):
            env['run_generation'](job)
        env['handler'].assert_not_called()
        job.sampler_name = 'euler'
        job.results = ['partial.png']
        env['handler'].side_effect = lambda *a, **k: setattr(job, 'last_stop', 'stop')
        with patch.object(sd_cpp, 'render') as render:
            env['run_generation'](job)
            render.assert_not_called()
        env['pipeline'].release_models.assert_called_once()
        self.assertTrue(job.interrupted)

    def test_comparison_aborts_on_replaced_checkpoint(self):
        env, job, _ = self.worker_fixture()
        job.renderer = sd_cpp.COMPARE

        def replace_model(task, **kwargs):
            task.results.append('native.png')
            self.path.write_bytes(b'changed')

        env['handler'].side_effect = replace_model
        with patch.object(sd_cpp, 'render') as render, self.assertRaisesRegex(sd_cpp.BackendError, 'changed'):
            env['run_generation'](job)
        render.assert_not_called()
        self.assertEqual(job.results, ['native.png'])
