"""Tiny local fixtures exercise Z-Image wiring without model downloads or a GPU."""
import ast
from dataclasses import replace
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from safetensors.numpy import save_file

from modules import sd_cpp, sd_cpp_split as turbo
from modules.sd_cpp_session import prepare


class Turbo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='z image ')
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        self.config = SimpleNamespace(paths_diffusion_models=[root / 'diffusion_models'],
                                      paths_text_encoders=[root / 'text_encoders'], path_vae=root / 'vae')
        self.model = root / 'diffusion_models' / 'z_image_turbo-0-fixture.gguf'
        self.encoder = root / 'text_encoders' / 'Qwen3-4B-Instruct-2507-Q4_K_M-fixture.gguf'
        self.vae = root / 'vae' / 'ae-fixture.safetensors'
        self.files = self.model, self.encoder, self.vae
        self.names = [p.name for p in self.files]
        for path in self.files:
            path.parent.mkdir()
        for path in self.files[:2]:
            path.write_bytes(struct.pack('<4sIQQ', b'GGUF', 3, 1, 0) + bytes(64))
        save_file({'decoder.conv_in.weight': np.zeros((1, 16, 1, 1), np.float32)}, str(self.vae))
        self.req = sd_cpp.RenderRequest(self.model, 'local tree', '', 64, 80, 31, 8, 1., 'euler', 'normal',
                                        1, vae=self.vae, reuse=True, split_backend=sd_cpp.Z_IMAGE, llm=self.encoder)

    def test_discovery_and_split_weights(self):
        for name in ('z_image_bf16.safetensors', 'z_image_turbo_patch_lora.safetensors', 'other.gguf'):
            self.model.with_name(name).touch()
        self.encoder.with_name('Qwen3-8B.gguf').touch()
        self.vae.with_name('sdxl.safetensors').touch()
        self.assertEqual(turbo.choices(self.config), [[n] for n in self.names])
        self.assertEqual(turbo.resolve(self.config, self.names), self.files)
        model = self.model.with_name('z_image_turbo_bf16.safetensors')
        encoder = self.encoder.with_name('qwen_3_4b.safetensors')
        matrix = np.zeros((2, 2560), np.float16)
        save_file({'cap_embedder.1.weight': matrix}, str(model))
        save_file({'model.embed_tokens.weight': matrix}, str(encoder))
        self.assertEqual(turbo.resolve(self.config, [model.name, encoder.name, self.vae.name]),
                         (model, encoder, self.vae))
        self.assertEqual([row[0] for row in turbo.choices(self.config)], self.names)

    def test_rejects_bad_paths_missing_slots_and_wrong_vae(self):
        for i, bad in enumerate(self.names):
            for value in (None, '', '../' + bad, str(self.files[i]), 'model.bin', 'x:' + bad):
                selection = self.names.copy()
                selection[i] = value
                with self.assertRaises(sd_cpp.BackendError):
                    turbo.resolve(self.config, selection)
        save_file({'decoder.conv_in.weight': np.zeros((1, 4, 1, 1), np.float32)}, str(self.vae))
        with self.assertRaisesRegex(sd_cpp.BackendError, 'FLUX VAE'):
            turbo.resolve(self.config, self.names)
        self.encoder.write_bytes(b'GGUF')
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Qwen3'):
            turbo.resolve(self.config, self.names)
        self.model.unlink()
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Missing Z-Image'):
            turbo.resolve(self.config, self.names)

    def test_helper_and_cli_agree_and_ignore_sd_experiments(self):
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_SPEED='sage-spectrum',
                        FOOOCUS_CPP_QUANT='q8_0', FOOOCUS_CPP_LINEAR='i8', FOOOCUS_CPP_KV='1',
                        FOOOCUS_CPP_CONV_DIRECT='on', FOOOCUS_CPP_UNBATCH='1', FOOOCUS_CPP_MMAP='1'):
            command = self.req.arguments()
            key, job = prepare(Path(sys.executable), self.req, True, True)
            self.assertTrue(self.req.can_reuse)
            self.assertFalse(self.req.kv_enabled)
            self.assertIsNone(self.req.speed_mode)
            self.assertEqual(job['context'], dict(diffusion_model_path=str(self.model),
                             llm_path=str(self.encoder), vae_path=str(self.vae), params_backend='*=cpu',
                             enable_mmap=True, run_once=False))
            image = job['image']
            for option, field in (('--sampling-method', 'sample.method'), ('--scheduler', 'sample.scheduler'),
                                  ('--steps', 'sample.steps'), ('--cfg-scale', 'sample.guidance.txt_cfg')):
                self.assertEqual(command[command.index(option) + 1], str(image[field]))
            self.assertEqual(image['sample.scheduler'], 'discrete')
            self.assertNotIn('clip_skip', image)
            for flag, path in zip(('--diffusion-model', '--llm', '--vae'), self.files):
                self.assertEqual(command[command.index(flag) + 1], str(path))
            self.assertIn('--offload-to-cpu', command)
            self.assertFalse(set(command) & {'--model', '--clip-skip', '--negative-prompt-file', '--attn-type'})
            self.assertNotIn(self.req.prompt, command)
            self.assertEqual(key, prepare(Path(sys.executable), replace(self.req, seed=2), False, True)[0])
            self.encoder.write_bytes(self.encoder.read_bytes() + b'x')
            self.assertNotEqual(key, prepare(Path(sys.executable), self.req, True, True)[0])

    def test_cli_fallback_output_and_cancel(self):
        def simulate(command, directory, cancelled, progress, steps, *args):
            self.assertEqual((directory / 'prompt.txt').read_text(), 'local tree')
            self.assertEqual(steps, 8)
            progress(8)
            Image.new('RGB', (64, 80)).save(directory / 'image.png')
        progress = Mock()
        with patch.object(sd_cpp, '_run', side_effect=simulate) as run:
            pixels = sd_cpp.render(sys.executable, self.req, lambda: False, progress)
            self.assertEqual(pixels.shape, (80, 64, 3))
            progress.assert_called_once_with(8)
            with self.assertRaises(sd_cpp.Cancelled):
                sd_cpp.render(sys.executable, self.req, lambda: True, progress)
            run.assert_called_once()

    def test_controls_preserve_sd_selection_and_composition(self):
        from modules import flags
        root = Path(sd_cpp.__file__).parents[1]
        source = (root / 'webui.py').read_text(encoding='utf-8')
        controls = ast.parse(source[source.index('ctrls = [currentTask,'):source.index('def parse_meta(')]
                             .replace('\n        ', '\n'))
        config = SimpleNamespace(default_max_lora_number=1, default_controlnet_image_count=0, default_enhance_tabs=0)
        args = SimpleNamespace(sd_cpp='sd-cli', disable_image_log=False, disable_metadata=False)
        inputs = {n.id: False for n in ast.walk(controls) if isinstance(n, ast.Name)}
        inputs.update(args_manager=SimpleNamespace(args=args), renderer=sd_cpp.SD_CPP,
                      z_encoder=self.names[1], z_vae=self.names[2], style_selections=['V2'], image_seed=42,
                      cpp_tiled_vae=True, cpp_ucache=True, base_model='base.safetensors', guidance_scale=4.,
                      performance_selection='Speed', sampler_name='dpmpp_2m_sde_gpu', scheduler_name='karras',
                      freeu_ctrls=[False]*5, inpaint_ctrls=[False]*8, enhance_ctrls=[], ip_ctrls=[],
                      lora_ctrls=[True, 'offset', .1],
                      z_loras=[True, str(Path('Z-Image') / 'detail.safetensors'), .6],
                      flux_loras=[True, 'None', 1.], flux3_loras=[True, 'None', 1.], krea_loras=[True, 'None', 1.], composition_data='boxes', metadata_scheme=flags.MetadataScheme.FOOOCUS.value)
        cls = next(node for node in ast.parse((root / 'modules/async_worker.py').read_bytes()).body
                   if isinstance(node, ast.ClassDef) and node.name == 'AsyncTask')
        env = dict(sd_cpp=sd_cpp, modules=SimpleNamespace(config=config), EMPTY_COMPOSITION='empty')
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<task>', 'exec'), env)
        mocks = {'args_manager': inputs['args_manager'], 'modules.config': config,
                 'modules.guidance': SimpleNamespace(GUIDANCE_STANDARD='Standard'),
                 'modules.util': SimpleNamespace(get_enabled_loras=lambda rows: [(n, v) for enabled, n, v in rows if enabled and n != 'None']),
                 'modules.sdxl_styles': SimpleNamespace(filter_styles=lambda styles, warn: styles)}
        with patch.dict(sys.modules, mocks):
            def task(backend):
                inputs['base_model'] = (turbo.BASE_PREFIX[backend] + self.names[0] if backend == sd_cpp.Z_IMAGE
                                        else turbo.BASE_PREFIX[backend] + inputs['flux_model'] if backend == sd_cpp.FLUX_KLEIN
                                        else 'base.safetensors')
                exec(compile(controls, '<controls>', 'exec'), inputs)
                return env['AsyncTask'](inputs['ctrls'][1:])
            z = task(sd_cpp.Z_IMAGE)
            self.assertEqual(list(z.split_files), self.names)
            self.assertEqual((z.steps, z.cfg_scale, z.composition), (8, 1., 'boxes'))
            self.assertTrue(z.cpp_tiled_vae)
            self.assertEqual(z.loras, [(str(Path('Z-Image') / 'detail.safetensors'), .6)])
            self.assertFalse(z.cpp_ucache)
            inputs.update(flux_model='flux-2-klein-4b.gguf', flux_encoder='qwen_3_4b.safetensors',
                          flux_vae='flux2-vae.safetensors')
            flux = task(sd_cpp.FLUX_KLEIN)
            self.assertEqual(flux.split_files, (inputs['flux_model'], inputs['flux_encoder'], inputs['flux_vae']))
            self.assertEqual((flux.steps, flux.scheduler_name, flux.composition), (4, 'flux2', 'boxes'))
            self.assertEqual(task(sd_cpp.Z_IMAGE).steps, 8)
            sd = task(sd_cpp.SD_CPP)
            self.assertEqual((sd.steps, sd.cfg_scale, sd.composition), (30, 4., 'boxes'))
            self.assertEqual((sd.sampler_name, sd.scheduler_name), ('dpmpp_2m_sde_gpu', 'karras'))
            self.assertEqual((sd.base_model_name, sd.style_selections), ('base.safetensors', ['V2']))
            self.assertTrue(sd.cpp_ucache)
            self.assertFalse(hasattr(sd, 'cpp_finish'))
            inputs.update(finish_method='Refine (same size)', finish_strength=.25, finish_steps=7, finish_keep=True,
                          finish_model=turbo.BASE_PREFIX[sd_cpp.Z_IMAGE] + self.names[0])
            self.assertEqual(task(sd_cpp.FLUX_KLEIN).cpp_finish,
                             ('Refine (same size)', inputs['finish_model'], .25, 7, True, tuple(self.names[1:])))
            inputs['renderer'] = sd_cpp.COMPARE
            self.assertFalse(hasattr(task(sd_cpp.SD_CPP), 'cpp_finish'))

    def test_invalid_recipe_does_not_run(self):
        for change in (dict(width=72), dict(vae=None), dict(cfg=4.), dict(steps=61), dict(ucache=True),
                       dict(negative='fog'), dict(prompt='<lora:test:1>'),
                       dict(xl_refiner=self.model), dict(scheduler='karras')):
            with self.subTest(change=change), self.assertRaises(sd_cpp.BackendError):
                replace(self.req, **change).arguments()

    def test_startup_without_sd_checkpoint_only_with_cpp(self):
        path = Path(sd_cpp.__file__).parents[1] / 'launch.py'
        node = next(n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.FunctionDef)
                    and n.name == 'download_models')
        self.config.paths_checkpoints = [str(self.root / 'checkpoints')]
        self.config.get_model_filenames = lambda _: []
        env = dict(root=self.root, os=os, config=self.config, args=SimpleNamespace(sd_cpp='sd-cli'),
                   model_downloads_disabled=True)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), env)
        params = ('missing.safetensors', [], {}, {}, {}, {})
        self.assertEqual(env['download_models'](*params), (None, {}))
        env['args'].sd_cpp = None
        with self.assertRaises(FileNotFoundError):
            env['download_models'](*params)
