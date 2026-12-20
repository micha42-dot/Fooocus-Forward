"""Exercise the feature boundaries without loading torch, trackers or real weights."""
import ast
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class OptionalDependencies(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((12, 16, 3), dtype=np.uint8)
        self.blocked = dict(torch=None, rembg=None, segment_anything=None, translators=None,
                            transformers=None, **{'extras.GroundingDINO.util.inference': None,
                                                  'extras.sam.predictor': None})
        with patch.dict(sys.modules, self.blocked):
            mod = runpy.run_path(str(ROOT / 'extras/inpaint_mask.py'))
        self.generate = mod['generate_mask_from_image']
        self.options = mod['SAMOptions']

    def test_rembg_and_sam3_do_not_import_local_sam(self):
        rembg = Mock()
        rembg.remove.return_value = self.image
        remote = Mock()
        remote.generate_sam3_mask.return_value = (self.image, 1, 1, 1)
        with patch.dict(sys.modules, {**self.blocked, 'rembg': rembg}):
            self.assertIs(self.generate(self.image, 'u2net')[0], self.image)
            rembg.new_session.assert_called_once_with('u2net')
        with patch.dict(sys.modules, {**self.blocked, 'extras.sam3_client': remote}):
            self.assertIs(self.generate(self.image, 'sam3', sam_options=self.options('dog'))[0], self.image)
            remote.generate_sam3_mask.assert_called_once()

    def test_zero_boxes_skip_segmentation_and_return_a_black_mask(self):
        detector, boxes = Mock(), Mock()
        boxes.size.return_value = 0
        detector.default_groundingdino.return_value = (None, boxes, [], [])
        with patch.dict(sys.modules, {**self.blocked, 'extras.GroundingDINO.util.inference': detector}):
            mask, *counts = self.generate(self.image, return_instances=True)
            self.assertEqual(counts, [0, 0, 0, []])
            np.testing.assert_array_equal(mask, self.image)
            self.assertEqual(mask.dtype, np.uint8)

    def test_detection_limit_precedes_sam_and_preserves_overlap_and_order(self):
        detector, predictor, config, amg = Mock(), Mock(), Mock(), Mock()
        boxes = np.tile([.5, .5, .25, .25], (4, 1))
        source = Mock()
        source.size.return_value = 4
        source.__mul__ = Mock(side_effect=lambda scale: boxes * scale)
        detector.default_groundingdino.return_value = (None, source, np.ones(4), [])
        predictor.transform.apply_boxes_torch.side_effect = lambda selected, _: selected
        masks = np.zeros((4, 1, 12, 16), bool)
        for i in range(4):
            masks[i, 0, :, i:i + 2] = True

        class Masks:
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, key):
                return Masks(self.data[key])

            def to(self, device):
                return SimpleNamespace(numpy=lambda: self.data)

        predictor.predict_torch.side_effect = lambda **kw: (Masks(masks[:len(kw['boxes'])]), None, None)
        amg.remove_small_regions.side_effect = lambda mask, area, mode: (mask, False)
        deps = {'torch': SimpleNamespace(Tensor=np.asarray), 'modules.config': config,
                'extras.GroundingDINO.util.inference': detector,
                'segment_anything': SimpleNamespace(sam_model_registry={'vit_b': Mock()}),
                'segment_anything.utils.amg': amg,
                'extras.sam.predictor': SimpleNamespace(SamPredictor=lambda model: predictor)}
        with patch.dict(sys.modules, deps):
            for limit, count in [(2, 2), (0, 4), (10, 4)]:
                options = self.options(max_detections=limit, dino_erode_or_dilate=1)
                result = self.generate(self.image, sam_options=options, return_instances=True)
                self.assertEqual(options.max_detections, limit)
                self.assertEqual(result[1:4], (4, count, count))
                self.assertEqual(len(result[4]), count)
                actual = predictor.predict_torch.call_args.kwargs['boxes']
                np.testing.assert_allclose(actual, np.tile([5, 3.5, 11, 8.5], (count, 1)))
                for i, mask in enumerate(result[4]):
                    np.testing.assert_array_equal(mask, masks[i, 0] * 255)
                expected = np.any(masks[:count, 0], axis=0).astype(np.uint8) * 255
                np.testing.assert_array_equal(result[0], np.repeat(expected[:, :, None], 3, axis=2))

    def test_missing_translator_keeps_prompt_and_can_retry(self):
        with patch.dict(sys.modules, self.blocked):
            translate = runpy.run_path(str(ROOT / 'modules/translator.py'))['translate2en']
            self.assertEqual(translate('Baum', 'prompt'), 'Baum')
        client = Mock()
        client.translate_text.return_value = 'tree'
        with patch.dict(sys.modules, translators=client):
            self.assertEqual(translate('Baum', 'prompt'), 'tree')

    def test_prompt_helpers_and_reporting_do_not_require_opencv_or_torch(self):
        with patch.dict(sys.modules, {**self.blocked, 'cv2': None, 'modules.config': SimpleNamespace(),
                                      'modules.sdxl_styles': SimpleNamespace()}):
            helpers = runpy.run_path(str(ROOT / 'modules/util.py'))
            self.assertIs(helpers['erode_or_dilate'](self.image, 0), self.image)
            runpy.run_path(str(ROOT / 'modules/performance_metrics.py'))
        opencv = Mock()
        with patch.dict(sys.modules, cv2=opencv):
            helpers['erode_or_dilate'](self.image, 2)
            helpers['erode_or_dilate'](self.image, -3)
        self.assertEqual(opencv.dilate.call_args.kwargs['iterations'], 2)
        self.assertEqual(opencv.erode.call_args.kwargs['iterations'], 3)

    def test_guidance_settings_and_prompt_cleanup_are_independent_of_model_loaders(self):
        with patch.dict(sys.modules, self.blocked):
            guidance = runpy.run_path(str(ROOT / 'modules/guidance.py'))
            self.assertEqual(guidance['normalize_guidance_mode']('unknown'), 'Standard')
        worker = ast.parse((ROOT / 'modules/async_worker.py').read_bytes())
        imports = [n.module for n in next(n for n in worker.body if getattr(n, 'name', '') == 'worker').body
                   if isinstance(n, ast.ImportFrom)]
        self.assertNotIn('extras.expansion', imports)
        util = ast.parse((ROOT / 'modules/util.py').read_bytes())
        cleanup = next(n for n in util.body if getattr(n, 'name', '') == 'safe_str')
        scope = {}
        exec(compile(ast.Module(body=[cleanup], type_ignores=[]), '<prompt>', 'exec'), scope)
        self.assertEqual(scope['safe_str']('  one   two, . '), 'one two')
