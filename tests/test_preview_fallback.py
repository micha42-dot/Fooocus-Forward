"""Exercise the native preview callback without importing the GPU pipeline."""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class PreviewFallback(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'modules/core.py'
        node = next(n for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'get_previewer')
        node.decorator_list = []
        self.load = Mock(side_effect=FileNotFoundError)
        self.sdxl = type('SDXL', (), {})
        formats = SimpleNamespace(SDXL=self.sdxl)
        scope = dict(os=os, np=np, VAE_approx_models={}, torch=SimpleNamespace(load=self.load),
                     ldm_patched=SimpleNamespace(modules=SimpleNamespace(latent_formats=formats)))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
        self.get_previewer = scope['get_previewer']
        config = SimpleNamespace(path_vae_approx='preview')
        modules = patch.dict(sys.modules, {'modules.config': config})
        modules.start()
        self.addCleanup(modules.stop)

    def test_missing_weights_project_first_sample_for_both_families(self):
        for fmt, name in ((self.sdxl(), 'xlvaeapp.pth'), (SimpleNamespace(), 'vaeapp_sd15.pth')):
            with self.subTest(name=name):
                fmt.latent_rgb_factors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
                preview = self.get_previewer(SimpleNamespace(model=SimpleNamespace(latent_format=fmt)))
                self.load.assert_called_with(os.path.join('preview', name), map_location='cpu', weights_only=True)
                first = Mock()
                first.detach.return_value.cpu.return_value.float.return_value.numpy.return_value = np.array(
                    [[[-2., 2.]], [[0., -1.]], [[1., 0.]], [[5., 8.]]], dtype=np.float32)
                result = preview([first, None], 1, 30)
                self.assertEqual(result.dtype, np.uint8)
                np.testing.assert_array_equal(result, [[[0, 127, 255], [255, 0, 127]]])

    def test_missing_weights_without_factors_disable_only_preview(self):
        model = SimpleNamespace(model=SimpleNamespace(latent_format=SimpleNamespace(latent_rgb_factors=None)))
        with patch('builtins.print') as log:
            self.assertIsNone(self.get_previewer(model))
        self.assertIn('Preview disabled', log.call_args.args[0])

    def test_broken_weights_still_raise(self):
        self.load.side_effect = RuntimeError('invalid weights')
        model = SimpleNamespace(model=SimpleNamespace(latent_format=self.sdxl()))
        with self.assertRaisesRegex(RuntimeError, 'invalid weights'):
            self.get_previewer(model)
