"""FLUX.2 Klein 4B contracts, independent of CUDA, torch and full weights."""
import ast
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
from typing import Callable
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from safetensors.numpy import save_file

from modules import flags, sd_cpp, sd_cpp_split as split
from modules.sd_cpp_session import prepare


class Klein(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='flux klein ')
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.config = SimpleNamespace(paths_diffusion_models=[root / 'diffusion_models'],
                                      paths_text_encoders=[root / 'text_encoders'], path_vae=root / 'vae')
        self.model = root / 'diffusion_models' / 'flux-2-klein-4b-Q4_0-fixture.gguf'
        self.encoder = root / 'text_encoders' / 'Qwen3-4B-Q4_K_M-fixture.gguf'
        self.vae = root / 'vae' / 'flux2-vae-fixture.safetensors'
        self.paths = self.model, self.encoder, self.vae
        self.names = [p.name for p in self.paths]
        for path in self.paths:
            path.parent.mkdir()
        for path in self.paths[:2]:
            path.write_bytes(struct.pack('<4sIQQ', b'GGUF', 3, 1, 0) + bytes(64))
        save_file({'decoder.conv_in.weight': np.zeros((1, 32, 1, 1), np.float32)}, str(self.vae))
        self.req = sd_cpp.RenderRequest(self.model, 'new sky', '', 64, 80, 31, 4, 1., 'euler', 'flux2', 1,
                                        vae=self.vae, reuse=True, split_backend=sd_cpp.FLUX_KLEIN, llm=self.encoder)

    def test_selects_distilled_four_billion_only(self):
        for other in ('flux-2-klein-base-4b.safetensors', 'flux2-klein-4b-base.gguf',
                      'flux-2-klein-9b.gguf', 'flux2-klein-4b-lora.safetensors', 'z_image_turbo-Q4_K.gguf'):
            self.model.with_name(other).touch()
        self.encoder.with_name('Qwen3-4B-Instruct-2507-Q4_K_M.gguf').touch()
        self.vae.with_name('ae.safetensors').touch()
        self.assertEqual(split.choices(self.config, sd_cpp.FLUX_KLEIN), [[n] for n in self.names])
        self.assertEqual(split.resolve(self.config, self.names, sd_cpp.FLUX_KLEIN), self.paths)
        self.assertEqual(split.initial_backend(self.config), sd_cpp.FLUX_KLEIN)
        self.vae.with_name('ae.safetensors').unlink()
        self.assertEqual(split.initial_backend(self.config), sd_cpp.FLUX_KLEIN)
        for i, bad in enumerate(('../' + self.names[0], 'Qwen3-8B.gguf', 'ae.safetensors')):
            with self.assertRaises(sd_cpp.BackendError):
                selection = self.names.copy()
                selection[i] = bad
                split.resolve(self.config, selection, sd_cpp.FLUX_KLEIN)

    def test_rejects_mislabeled_sd_vae_and_wrong_transformer(self):
        model = self.model.with_name('flux-2-klein-4b.safetensors')
        save_file({'txt_in.weight': np.zeros((2, 7680), np.float16)}, str(model))
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Klein'):
            split.resolve(self.config, [model.name, *self.names[1:]], sd_cpp.FLUX_KLEIN)
        save_file({'decoder.conv_in.weight': np.zeros((1, 16, 1, 1), np.float32)}, str(self.vae))
        with self.assertRaisesRegex(sd_cpp.BackendError, 'FLUX.2 VAE'):
            split.resolve(self.config, self.names, sd_cpp.FLUX_KLEIN)

    def test_shared_schedule_native_and_fallback(self):
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='sage-spectrum', FOOOCUS_CPP_DEVICE='cuda'):
            command = self.req.arguments()
            key, job = prepare(Path(sys.executable), self.req, True, True)
            self.assertEqual(job['context']['llm_path'], str(self.encoder))
            self.assertEqual(job['context']['params_backend'], '*=cpu')
            self.assertEqual(job['image']['sample.scheduler'], 'flux2')
            self.assertEqual(job['image']['sample.steps'], 4)
            self.assertEqual(job['image']['sample.guidance.txt_cfg'], 1.)
            self.assertEqual(command[command.index('--scheduler') + 1], 'flux2')
            self.assertNotIn('--attn-type', command)
            self.assertNotIn('--cache-mode', command)
            self.assertNotIn('flux2', sd_cpp.SCHEDULERS)
            z = replace(self.req, split_backend=sd_cpp.Z_IMAGE, scheduler='normal', steps=8)
            self.assertNotEqual(key, prepare(Path(sys.executable), z, True, True)[0])
            self.assertTrue(self.req.can_reuse)
        for change in (dict(steps=61), dict(scheduler='normal'), dict(llm=None), dict(width=72),
                       dict(negative='fog'), dict(ucache=True), dict(split_backend=None)):
            with self.assertRaises(sd_cpp.BackendError):
                replace(self.req, **change).arguments()

    def test_masked_edits_use_source_context_on_split_models(self):
        # Load the request builder without the optional OpenCV dependency.
        path = Path(sd_cpp.__file__).with_name('sd_cpp_images.py')
        edit_class = next(node for node in ast.parse(path.read_bytes()).body
                          if isinstance(node, ast.ClassDef) and node.name == 'Edit')
        namespace = dict(dataclass=dataclass, replace=replace, np=np, Callable=Callable,
                         FLUX_BACKENDS=sd_cpp.FLUX_BACKENDS, KREA_TURBO=sd_cpp.KREA_TURBO,
                         MASK_REFERENCE_BACKENDS=sd_cpp.MASK_REFERENCE_BACKENDS, math=math)
        exec(compile(ast.Module(body=[edit_class], type_ignores=[]), str(path), 'exec'), namespace)
        edit = namespace['Edit']
        original = np.full((64, 64, 3), 91, np.uint8)
        mask = np.full((64, 80), 255, np.uint8)
        canvas = np.pad(original, ((0, 0), (0, 16), (0, 0)), constant_values=19)

        for family in (*sd_cpp.FLUX_BACKENDS, sd_cpp.Z_IMAGE, sd_cpp.KREA_TURBO):
            with self.subTest(family=family):
                base = replace(self.req, split_backend=family, scheduler=sd_cpp.SPLIT_BACKENDS[family][1])
                outpaint = edit('Outpaint', canvas, .7, mask, canvas, (0, 64, 0, 80),
                                padding=((0, 0), (0, 16)), reference_config=self.config)
                if family == sd_cpp.KREA_TURBO:
                    self.assertFalse(outpaint.request(base).references)
                    base = replace(base, loras=((self.model.with_name('editing.safetensors'), 1.),))
                with patch.object(split, 'reference_vision', return_value=self.encoder):
                    request = outpaint.request(base)
                np.testing.assert_array_equal(request.references[0], original)
                self.assertIs(request.init_image, canvas)
                self.assertIs(request.mask, mask)
                if family != sd_cpp.Z_IMAGE:
                    self.assertIn('Extend the existing scene', request.prompt)
                self.assertIn(base.prompt, request.prompt)
                self.assertIn('--init-img', request.arguments())
                self.assertIn('--mask', request.arguments())
                self.assertIn('--ref-image', request.arguments())
                with patch.object(split, 'reference_vision', return_value=self.encoder):
                    repair = edit('Inpaint', canvas, .72, mask, canvas, (0, 64, 0, 80),
                                  reference_config=self.config).request(base)
                np.testing.assert_array_equal(repair.references[0], canvas)
                if family != sd_cpp.Z_IMAGE:
                    self.assertIn('Edit only the masked area', repair.prompt)

    def test_reference_edit_uses_private_cli_inputs(self):
        a = np.full((80, 64, 3), 91, np.uint8)
        b = np.full((1080, 1920, 4), 35, np.uint8)
        job = SimpleNamespace(renderer=sd_cpp.FLUX_KLEIN, enhance_checkbox=False, input_image_checkbox=True,
                              current_tab='ip', cn_tasks={flags.cn_ip: [(a, .5, .6), (b, .3, .9)]}, warn=Mock())
        req = replace(self.req, references=split.references(job))
        job.warn.assert_called_once()
        self.assertFalse(req.can_reuse)
        self.assertLess(req.references[1].shape[1], 1920)
        def run(command, directory, *_):
            self.assertEqual(command.count('--ref-image'), 2)
            self.assertNotIn('--init-img', command)
            for i, value in enumerate((91, 35)):
                with Image.open(directory / f'reference-{i}.png') as im:
                    self.assertEqual(im.mode, 'RGB')
                    self.assertEqual(im.width % 16, 0)
                    self.assertEqual(im.getpixel((0, 0)), (value,) * 3)
            Image.new('RGB', (64, 80)).save(directory / 'image.png')
        with patch.object(sd_cpp, '_run', side_effect=run) as cli:
            sd_cpp.render(sys.executable, req, lambda: False, Mock())
            self.assertFalse(cli.call_args.args[1].exists())
        self.assertEqual(split.references(SimpleNamespace(**(vars(job) | dict(current_tab='inpaint')))), ())
        for change in (dict(cn_tasks={}), dict(cn_tasks={flags.cn_ip_face: [(a, .5, .6)]}),
                       dict(renderer=sd_cpp.Z_IMAGE)):
            with self.assertRaises(sd_cpp.BackendError):
                split.references(SimpleNamespace(**(vars(job) | change)))
