"""LoRA routing must assign mixed SDXL and SD 1.5 adapters without real files."""
import contextlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules import sd_cpp_loras
from modules import sd_cpp_sd1
from modules.sd_cpp import BackendError
from modules.sd_cpp_loras import SD1, XL, family, route
from modules.sd_cpp_sd1 import Refiner


def reader(pairs, metadata=None):
    """Mimic a safetensors reader: dotted keys and their tensor shapes."""
    shapes = dict(pairs)
    return SimpleNamespace(keys=lambda: list(shapes),
                           get_slice=lambda key: SimpleNamespace(get_shape=lambda: shapes[key]),
                           metadata=lambda: dict(metadata or {}))


def cross(index, width):
    key = f'model.diffusion_model.input_blocks.{index}.1.attn2.to_k.lora_down.weight'
    return key, (1, width)


class TestFamily(unittest.TestCase):
    def test_cross_attention_width_decides_the_family(self):
        self.assertEqual(family(reader([cross(1, 768)])), SD1)
        self.assertEqual(family(reader([cross(1, 2048)])), XL)
        self.assertEqual(family(reader([cross(1, 1024)])), 'incompatible')
        # A CLIP-L width of 768 alone also occurs in SDXL text adapters.
        self.assertEqual(family(reader([cross(1, 768), ('lora_te2_mlpc4.fc1.beta', (1, 1))])), 'incompatible')

    def test_text_encoder_and_metadata_fallbacks(self):
        te_only = reader([('lora_te2_mlpc4.fc1.beta', (1, 1))])
        self.assertEqual(family(te_only), XL)
        meta = reader([], metadata={'ss_base_model_version': 'sd-v1-5'})
        self.assertEqual(family(meta), SD1)
        meta = reader([], metadata={'modelspec.architecture': 'stable-diffusion-xl-v1-base'})
        self.assertEqual(family(meta), XL)
        for value in ('sd_xl_refiner_1.0', 'sd_v2', 'flux-dev', 'sd3'):
            self.assertEqual(family(reader([], metadata={'ss_base_model_version': value})), 'incompatible')
        self.assertEqual(family(reader([], metadata={'ss_v2': 'true'})), 'incompatible')
        self.assertIsNone(family(reader([])))


class TestRoute(unittest.TestCase):
    def setUp(self):
        import tempfile
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.xl, self.sd15, self.plain = (root / name for name in
                                          ('xl.safetensors', 'sd15.safetensors', 'plain.safetensors'))
        for path in (self.xl, self.sd15, self.plain):
            path.touch()
        self.warn = Mock()
        self.selected = [('xl.safetensors', .5), ('sd15.safetensors', -.25)]
        self.resolved = [(self.xl, .5), (self.sd15, -.25)]

    def route_with(self, kinds, **options):
        with patch.object(sd_cpp_loras, 'inspect_lora',
                          side_effect=lambda path, *_: kinds[path]):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                used, first, second = route(self.selected, self.resolved,
                                           warn=self.warn, **options)
        return used, first, second, output.getvalue()

    def test_resolve_and_route_share_header_until_equal_size_replacement(self):
        import os
        import numpy as np
        import safetensors
        from safetensors.numpy import save_file
        from modules.sd_cpp import resolve_loras
        tensor = {'lora_down.weight': np.zeros(1, np.float16)}
        save_file(tensor, self.xl, metadata={'ss_base_model_version': 'sdxl-v1'})
        stat = self.xl.stat()
        selected = self.selected[:1]
        refiner = Refiner(self.sd15, True)
        with patch.object(safetensors, 'safe_open', wraps=safetensors.safe_open) as opened:
            resolved = resolve_loras(selected, [self.xl.parent])
            self.assertEqual(route(selected, resolved, False, refiner, self.warn)[1:], (tuple(resolved), ()))
            opened.assert_called_once()
            save_file(tensor, self.plain, metadata={'ss_base_model_version': 'sd-v1-5'})
            os.utime(self.plain, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.plain.replace(self.xl)
            self.assertEqual(self.xl.stat().st_size, stat.st_size)
            self.assertEqual(route(selected, resolved, False, refiner, self.warn)[1:], ((), tuple(resolved)))
            self.assertEqual(opened.call_count, 2)

    def test_mixed_families_split_between_sdxl_base_and_sd1_refiner(self):
        used, first, second, text = self.route_with(
            {self.xl: XL, self.sd15: SD1}, sd1=False, refiner=Refiner(Path('r.safetensors'), True))
        self.assertEqual(used, self.selected)
        self.assertEqual(first, ((self.xl, .5),))
        self.assertEqual(second, ((self.sd15, -.25),))
        self.assertIn('xl.safetensors (0.5) -> base SDXL', text)
        self.assertIn('sd15.safetensors (-0.25) -> refiner SD 1.5', text)
        self.warn.assert_not_called()

    def test_xl_loras_reach_both_stages_of_a_joint_sdxl_refiner(self):
        used, first, second, text = self.route_with(
            {self.xl: XL, self.sd15: SD1}, sd1=False, refiner=Refiner(Path('r.safetensors'), False))
        self.assertEqual(used, [('xl.safetensors', .5)])
        self.assertEqual(first, ((self.xl, .5),))
        self.assertEqual(second, ((self.xl, .5),))
        self.assertIn('xl.safetensors (0.5) -> base SDXL, refiner SDXL', text)
        self.assertIn('Skipped LoRA sd15.safetensors (SD 1.5).', str(self.warn.call_args))
        self.assertNotIn('sd15', [entry[0] for entry in used])

    def test_without_a_refiner_every_adapter_targets_the_base(self):
        selected = [('SD15/old.safetensors', 1.), ('sub/xl.safetensors', 1.)]
        resolved = [(self.plain, 1.), (self.xl, 1.)]
        with patch.object(sd_cpp_loras, 'inspect_lora', side_effect=lambda *_: None):
            with contextlib.redirect_stdout(io.StringIO()):
                used, first, second = route(selected, resolved, sd1=True, refiner=None, warn=self.warn)
        self.assertEqual(used, selected)
        self.assertEqual(first, tuple(resolved))
        self.assertEqual(second, ())
        self.warn.assert_not_called()

    def test_unknown_family_warns_and_defaults_to_the_base(self):
        selected = [('plain.safetensors', 1.)]
        resolved = [(self.plain, 1.)]
        with patch.object(sd_cpp_loras, 'inspect_lora', side_effect=lambda *_: None):
            with contextlib.redirect_stdout(io.StringIO()):
                used, first, second = route(selected, resolved, sd1=False,
                                            refiner=Refiner(Path('r.safetensors'), True), warn=self.warn)
        self.assertEqual((used, first, second), (selected, tuple(resolved), ()))
        self.assertIn('Unknown LoRA family for plain.safetensors', str(self.warn.call_args))

    def test_unreadable_headers_raise_a_backend_error(self):
        missing = Path('missing.safetensors')
        with self.assertRaises(BackendError):
            route([('missing.safetensors', 1.)], [(missing, 1.)],
                  sd1=False, refiner=None, warn=self.warn)

    def test_specific_lora_errors_are_not_wrapped_as_generic_header_errors(self):
        path = Path('broken.safetensors')
        with patch.object(sd_cpp_loras, 'file_signature', return_value=(0, 0, 0)):
            with patch.object(sd_cpp_loras, 'inspect_lora',
                              side_effect=BackendError('Expected a LoRA adapter.')):
                with self.assertRaisesRegex(BackendError, '^Expected a LoRA adapter'):
                    route([('broken.safetensors', 1.)], [(path, 1.)],
                          sd1=False, refiner=None, warn=self.warn)
