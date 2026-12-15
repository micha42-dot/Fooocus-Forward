"""The detail comparison must degrade without the patched DLL and stay isolated."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from modules import sd_cpp
from modules.sd_cpp import BackendError, RenderRequest
from modules.sd_cpp_detail import classic_pair, variants


def portable(root, detail_dll):
    cli = root / 'sd-cli.exe'
    cli.touch()
    (root / 'stable-diffusion.dll').touch()
    if detail_dll:
        (root / 'forward-detail.dll').touch()
    return cli


class TestDetailComparison(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_KV='',
                              FOOOCUS_CPP_GRAPHS='', FOOOCUS_CPP_SPEED='', FOOOCUS_CPP_CONV_OFF='0')
        self.env.start()
        self.addCleanup(self.env.stop)
        self.request = RenderRequest(Path('model.safetensors'), 'a portrait', 'negative',
                                     1152, 896, 42, 30, 4, 'dpmpp_2m_sde_gpu', 'karras', 2)
        self.task = dict(prompt='a portrait', task_seed=42, positive=['a portrait'])

    def test_classic_pair_keeps_the_prompt_and_labels_both_sharpness_values(self):
        tasks, loras, has_prompt = classic_pair(([self.task], [('lora.safetensors', .5)], True))
        self.assertEqual([t['detail_label'] for t in tasks],
                         ['Classic sharpness 2', 'Classic sharpness 0'])
        self.assertEqual([t['detail_sharpness'] for t in tasks], [2, 0])
        self.assertTrue(all(t['prompt'] == 'a portrait' for t in tasks))
        self.assertEqual(loras, [('lora.safetensors', .5)])
        self.assertTrue(has_prompt)

    def test_variants_without_dll_compare_the_quality_ladder(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = portable(Path(folder), detail_dll=False)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                tasks, requests = variants(cli, self.request, self.task, (8, 9))
        self.assertEqual([t['detail_label'] for t in tasks],
                         ['CPP standard', 'CPP Spectrum Light', 'CPP SageAttention',
                          'CPP SageAttention + Spectrum Light', 'CPP INT8',
                          'CPP INT8 + Spectrum Light'])
        self.assertEqual([r.test_speed for r in requests],
                         ['', 'spectrum', 'sage', 'sage-spectrum', 'int8', 'int8-spectrum'])
        self.assertTrue(all(r.detail is None and r.reuse and not r.trace_cfg for r in requests))
        self.assertIn('forward-detail.dll not found', output.getvalue())

    def test_variants_below_sm80_keep_the_four_speed_variants(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = portable(Path(folder), detail_dll=False)
            tasks, requests = variants(cli, self.request, self.task, (7, 5))
        self.assertEqual([r.test_speed for r in requests], ['', 'spectrum', 'int8', 'int8-spectrum'])

    def test_variants_with_dll_add_the_sharpness_filter_variants(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = portable(Path(folder), detail_dll=True)
            tasks, requests = variants(cli, self.request, self.task, (8, 9))
        self.assertEqual(len(tasks), 8)
        self.assertEqual([r.detail for r in requests[-2:]], [0, 2])
        self.assertTrue(all(r.test_speed == '' for r in requests[-2:]))
        self.assertEqual([r.speed_mode for r in requests],
                         [None, 'spectrum', 'sage', 'sage-spectrum', 'int8', 'int8-spectrum',
                          None, None])

    def test_variants_rejects_unsupported_devices_and_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = portable(Path(folder), detail_dll=True)
            with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='vulkan'):
                self.assertRaises(BackendError, variants, cli, self.request, self.task, (8, 9))
            self.assertRaises(BackendError, variants, cli, self.request, self.task, (7, 4))
            masked = replace(self.request, cfg=1)
            self.assertRaises(BackendError, variants, cli, masked, self.task, (8, 9))
            masked = replace(self.request, ucache=True)
            self.assertRaises(BackendError, variants, cli, masked, self.task, (8, 9))
            with patch.dict(os.environ, FOOOCUS_CPP_KV='1'):
                self.assertRaises(BackendError, variants, cli, self.request, self.task, (8, 9))

    def test_render_routes_detail_variants_to_the_patched_library(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = portable(Path(folder), detail_dll=True)
            request = replace(self.request, reuse=True, test_speed='', detail=2)
            image = np.zeros((896, 1152, 3), np.uint8)
            with patch.object(sd_cpp, 'session', Mock(**{'render.return_value': image})) as session:
                result = sd_cpp.render(cli, request, lambda: False, Mock())
            self.assertTrue(np.array_equal(result, image))
            self.assertEqual(session.render.call_args.args[0].name, 'forward-detail.dll')
            session.render.assert_called_once()

    def test_render_rejects_detail_without_the_patched_library(self):
        with tempfile.TemporaryDirectory() as folder:
            cli = portable(Path(folder), detail_dll=False)
            request = replace(self.request, reuse=True, test_speed='', detail=0)
            self.assertRaises(BackendError, sd_cpp.render, cli, request, lambda: False, Mock())
