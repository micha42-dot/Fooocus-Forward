"""The fal-PEFT key rewrite must stay byte-faithful and report what it mapped."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.numpy import load_file, save_file

import tools.convert_fal_lora as cli
from modules.sd_cpp_lora_convert import convert, resolve, split_lora_files
from tools.sd_cpp import convert_fal_lora_standalone

HERE = Path(__file__).resolve().parent.parent / 'tools' / 'sd_cpp'


class ConvertFalLoraTest(unittest.TestCase):
    def test_renames_fal_prefix_and_preserves_tensor_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source = folder / 'tiabe.safetensors'
            save_file({
                'base_model.model.blocks.0.attn.wq.lora_A.weight':
                    np.arange(8, dtype=np.float32).reshape(2, 4),
                'base_model.model.blocks.0.attn.wq.lora_B.weight': np.ones((2, 4), np.float32),
                'base_model.model.txtfusion.layerwise_blocks.1.attn.wo.lora_A.weight':
                    np.zeros((3, 2), np.float32),
                'foreign.key': np.full((2,), 7., np.float32),
            }, source, metadata={'format': 'pt'})
            target = folder / 'out.safetensors'

            report = convert(source, target)

            self.assertEqual(report['mapped'], 3)
            self.assertEqual(report['layerwise'], 1)
            self.assertEqual(report['unmapped'], ['foreign.key'])
            tensors = load_file(target)
            self.assertEqual(set(tensors), {
                'diffusion_model.blocks.0.attn.wq.lora_A.weight',
                'diffusion_model.blocks.0.attn.wq.lora_B.weight',
                'diffusion_model.txtfusion.layerwise_blocks.1.attn.wo.lora_A.weight',
                'foreign.key'})
            # The untouched tensor bytes survive the header rewrite.
            self.assertEqual(tensors['foreign.key'].tolist(), [7., 7.])
            self.assertEqual(tensors['diffusion_model.blocks.0.attn.wq.lora_A.weight'].ravel().tolist(),
                             [0., 1., 2., 3., 4., 5., 6., 7.])

    def test_rejects_colliding_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'both.safetensors'
            save_file({
                'base_model.model.blocks.0.attn.wq.lora_A.weight': np.zeros((1,), np.float32),
                'diffusion_model.blocks.0.attn.wq.lora_A.weight': np.zeros((1,), np.float32),
            }, source)
            with self.assertRaises(ValueError):
                convert(source, source.with_name('out.safetensors'))

    def test_leaves_files_without_fal_keys_reported_as_unmapped(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'kohya.safetensors'
            save_file({'lora_unet_blocks.0.attn.wq.lora_down.weight': np.zeros((1,), np.float32)},
                      source)
            target = source.with_name('out.safetensors')

            report = convert(source, target)

            self.assertEqual(report['mapped'], 0)
            self.assertEqual(report['layerwise'], 0)
            self.assertEqual(report['unmapped'], ['lora_unet_blocks.0.attn.wq.lora_down.weight'])
            self.assertFalse(target.exists())

    def test_invalid_inputs_existing_output_and_nested_folders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            config = SimpleNamespace(paths_loras=[root])
            src = root / 'FLUX.3' / 'nested' / 'test.safetensors'
            src.parent.mkdir(parents=True)
            target = src.with_name('test (sd-cpp).safetensors')
            for data in (b'', b'not valid', bytes(9)):
                src.write_bytes(data)
                with self.assertRaises(ValueError):
                    convert(src, target)
                self.assertFalse(target.exists())
            save_file({'base_model.model.a': np.zeros(2)}, src)
            target.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                convert(src, target)
            self.assertEqual(target.read_bytes(), b'keep')
            relative = src.relative_to(root).as_posix()
            self.assertEqual(split_lora_files(config), [relative])
            self.assertEqual(resolve(config, relative), src)
            for name in (str(src), 'FLUX.3/../' + relative, 'SDXL/test.safetensors', None):
                with self.assertRaises(FileNotFoundError):
                    resolve(config, name)

    def test_interrupted_and_concurrent_conversion_leave_no_partial_output(self):
        from unittest.mock import patch
        import shutil

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target = root / 'src.safetensors', root / 'out.safetensors'
            save_file({'base_model.model.layer': np.ones(8)}, source)
            with patch.object(shutil, 'copyfileobj', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    convert(source, target)
            self.assertEqual(list(root.iterdir()), [source])
            copy = shutil.copyfileobj

            def concurrent_copy(*args, **kwargs):
                copy(*args, **kwargs)
                target.write_bytes(b'other writer')

            with patch.object(shutil, 'copyfileobj', side_effect=concurrent_copy):
                with self.assertRaises(FileExistsError):
                    convert(source, target)
            self.assertEqual(target.read_bytes(), b'other writer')
            self.assertEqual(set(root.iterdir()), {source, target})

    def test_folder_listing_covers_every_split_family(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'loras'
            krea = root / 'Krea 2 Turbo'
            flux2 = root / 'FLUX.2'
            krea.mkdir(parents=True)
            flux2.mkdir()
            save_file({'base_model.model.blocks.0.attn.wq.lora_A.weight': np.zeros((1,), np.float32)},
                      krea / 'Tiabe.safetensors')
            save_file({'base_model.model.blocks.0.attn.gate.lora_A.weight': np.zeros((1,), np.float32)},
                      flux2 / 'Tiabe-FLUX2.safetensors')
            (root / 'SDXL').mkdir()
            save_file({'x': np.zeros((1,), np.float32)}, root / 'SDXL' / 'Other.safetensors')
            config = SimpleNamespace(paths_loras=[str(root)])

            names = split_lora_files(config)

            self.assertEqual(names, ['FLUX.2/Tiabe-FLUX2.safetensors', 'Krea 2 Turbo/Tiabe.safetensors'])
            self.assertEqual(resolve(config, names[1]), krea / 'Tiabe.safetensors')
            with self.assertRaises(FileNotFoundError):
                resolve(config, 'Krea 2 Turbo/fehlt.safetensors')

    def test_folder_listing_cache_invalidates_nested_changes(self):
        from modules.sd_cpp_lora_convert import clear_lora_cache

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / 'FLUX.2' / 'nested'
            nested.mkdir(parents=True)
            first = nested / 'first.safetensors'
            first.touch()
            config = SimpleNamespace(paths_loras=[root])
            clear_lora_cache()
            self.assertEqual(split_lora_files(config), ['FLUX.2/nested/first.safetensors'])
            second = nested / 'second.safetensors'
            second.touch()
            self.assertEqual(split_lora_files(config), [
                'FLUX.2/nested/first.safetensors', 'FLUX.2/nested/second.safetensors'])
            second.unlink()
            self.assertEqual(split_lora_files(config), ['FLUX.2/nested/first.safetensors'])
            clear_lora_cache()

    def test_cli_wrapper_shares_the_module_entry_points(self):
        self.assertIs(cli.convert, convert)
        self.assertTrue(callable(cli.main))

    def test_standalone_twin_produces_identical_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source = folder / 'tiabe.safetensors'
            save_file({
                'base_model.model.blocks.0.attn.gate.lora_A.weight': np.zeros((1,), np.float32),
                'base_model.model.txtfusion.layerwise_blocks.2.attn.wo.lora_B.weight':
                    np.ones((1,), np.float32),
            }, source, metadata={'format': 'pt'})
            via_module = folder / 'module.safetensors'
            via_standalone = folder / 'standalone.safetensors'
            convert(source, via_module)
            convert_fal_lora_standalone.convert(source, via_standalone)
            self.assertEqual(via_module.read_bytes(), via_standalone.read_bytes())
            self.assertEqual(set(load_file(via_standalone)), {
                'diffusion_model.blocks.0.attn.gate.lora_A.weight',
                'diffusion_model.txtfusion.layerwise_blocks.2.attn.wo.lora_B.weight'})

    def test_console_diagnostics_survive_strict_cp1252(self):
        import io
        import sys
        from unittest.mock import patch

        stream = io.TextIOWrapper(io.BytesIO(), encoding='cp1252', errors='strict')
        with patch.object(sys, 'stdout', stream):
            cli.emit('Advanced → fal.ai LoRA Converter 東京')
            convert_fal_lora_standalone.emit('Geschrieben: Grüner Baum/東京.safetensors')
            stream.flush()
        output = stream.buffer.getvalue()
        self.assertIn(b'Advanced', output)
        self.assertIn(b'\\u2192', output)
        self.assertIn(b'\\u6771', output)

    def test_portable_bat_pair_ships_crlf_and_wires_the_standalone(self):
        bat = (HERE / 'Konvertiere-fal-LoRA.bat').read_bytes()
        self.assertNotIn(b'\n', bat.replace(b'\r\n', b''))
        self.assertIn(b'convert_fal_lora_standalone.py', bat)
        self.assertIn(b'python_embeded', bat)
        self.assertIn(b'set /p', bat)
        self.assertTrue((HERE / 'convert_fal_lora_standalone.py').is_file())


if __name__ == '__main__':
    unittest.main()
