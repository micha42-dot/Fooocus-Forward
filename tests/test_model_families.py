import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from modules import flags
from modules import model_families


class TestModelFamilies(unittest.TestCase):
    def test_empty_model_selection_and_missing_folders_are_unknown(self):
        for name, folders in [(None, ['checkpoints']), ('', ['checkpoints']), ('base.safetensors', [])]:
            with self.subTest(name=name, folders=folders):
                self.assertEqual(model_families.detect_model_family(name, folders), model_families.FAMILY_UNKNOWN)

    def test_context_dimensions_identify_supported_families(self):
        self.assertEqual(
            model_families.family_from_context_dimensions({768}),
            model_families.FAMILY_SD1,
        )
        self.assertEqual(
            model_families.family_from_context_dimensions({1024}),
            model_families.FAMILY_SD2,
        )
        self.assertEqual(
            model_families.family_from_context_dimensions({2048}),
            model_families.FAMILY_SDXL,
        )

    def test_ambiguous_dimensions_are_unknown(self):
        self.assertEqual(
            model_families.family_from_context_dimensions({768, 2048}),
            model_families.FAMILY_UNKNOWN,
        )

    def test_safetensors_header_is_detected_without_model_loading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = os.path.join(temp_dir, 'sd15.safetensors')
            save_file({
                'model.diffusion_model.input_blocks.1.1.'
                'transformer_blocks.0.attn2.to_k.weight': np.zeros((1, 768), np.float32),
            }, checkpoint_path)

            self.assertEqual(
                model_families.detect_checkpoint_family(checkpoint_path),
                model_families.FAMILY_SD1,
            )

    def test_equal_size_same_date_replacement_refreshes_menu_family(self):
        with tempfile.TemporaryDirectory() as folder:
            name = 'model.safetensors'
            path = os.path.join(folder, name)
            other = path + '.new'
            key = 'model.diffusion_model.input_blocks.1.1.attn2.to_k.weight'
            save_file({key: np.zeros((8, 768), np.float32)}, path)
            save_file({key: np.zeros((3, 2048), np.float32)}, other)
            stat = os.stat(path)
            self.assertEqual(stat.st_size, os.stat(other).st_size)
            self.assertEqual(model_families.detect_model_family(name, [folder]), model_families.FAMILY_SD1)
            os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            os.replace(other, path)
            self.assertEqual(model_families.detect_model_family(name, [folder]), model_families.FAMILY_SDXL)

    def test_catalog_cache_tracks_large_libraries_and_prunes_removed_files(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(model_families, '_family_cache', {}), \
                patch.object(model_families, '_read_safetensors_context_dimensions', return_value={2048}) as reader:
            paths = [os.path.join(folder, f'{i}.safetensors') for i in range(512)]
            for path in paths:
                with open(path, 'xb'):
                    pass
            for count in (256, 257, 512):
                names = [os.path.basename(p) for p in paths[:count]]
                model_families.prune_checkpoint_cache(names, [folder])
                for _ in range(2):
                    for path in paths[:count]:
                        self.assertEqual(model_families.detect_checkpoint_family(path), model_families.FAMILY_SDXL)
                    self.assertEqual(reader.call_count, count)
            os.unlink(paths[0])
            model_families.prune_checkpoint_cache(names[1:], [folder])
            self.assertEqual(len(model_families._family_cache), 511)
            with open(paths[-1], 'ab') as stream:
                stream.write(b'a')
            model_families.detect_checkpoint_family(paths[-1])
            self.assertEqual(reader.call_count, 513)

    def test_pruning_preserves_both_spellings_of_a_model_root(self):
        alias = os.path.abspath('short')
        real = os.path.abspath('long')
        paths = {os.path.normcase(os.path.join(folder, 'base.safetensors'))
                 for folder in (alias, real)}
        cache = dict.fromkeys(paths | {'obsolete'})
        with patch.object(model_families, '_family_cache', cache), patch.object(os.path, 'realpath', return_value=real):
            model_families.prune_checkpoint_cache(['base.safetensors'], [alias])
        self.assertEqual(set(cache), paths)

    def test_torch_checkpoint_is_detected_on_meta_device(self):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != 'torch':
                raise
            self.skipTest('Legacy .ckpt requires PyTorch')
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = os.path.join(temp_dir, 'sd15.ckpt')
            torch.save({
                'state_dict': {
                    'model.diffusion_model.input_blocks.1.1.'
                    'transformer_blocks.0.attn2.to_k.weight': torch.zeros(1, 768),
                },
            }, checkpoint_path)

            self.assertEqual(
                model_families.detect_checkpoint_family(checkpoint_path),
                model_families.FAMILY_SD1,
            )

    def test_sd15_presets_cover_512_and_768(self):
        self.assertIn('512*512', flags.sd15_aspect_ratios)
        self.assertIn('768*768', flags.sd15_aspect_ratios)
        self.assertTrue(all(
            int(dimension) % 64 == 0
            for ratio in flags.sd15_aspect_ratios
            for dimension in ratio.split('*')
        ))

    def test_resolution_falls_back_to_family_default(self):
        self.assertEqual(
            model_families.choose_resolution(
                '1152x896',
                ['512x512', '768x768'],
                '512x512',
            ),
            '512x512',
        )
        self.assertEqual(
            model_families.choose_resolution(
                '768x768',
                ['512x512', '768x768'],
                '512x512',
            ),
            '768x768',
        )


if __name__ == '__main__':
    unittest.main()
