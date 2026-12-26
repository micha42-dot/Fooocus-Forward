from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack
import os
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from safetensors.numpy import save

from modules import model_signature, sd_cpp, sd_cpp_downloads as downloads, sd_cpp_split as split


class SharedDownloads(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.shared = root / 'shared'
        self.config = SimpleNamespace(paths_diffusion_models=[root / 'models'],
                                      paths_text_encoders=[root / 'encoders', self.shared],
                                      path_vae=root / 'vae')
        self.content = {}

        def fixture(asset):
            if asset.filename.endswith('.gguf'):
                data = pack('<4sIQQ', b'GGUF', 3, 1, 0) + bytes(32) + asset.filename.encode()
            elif 'wan' in asset.filename:
                data = save({'decoder.conv1.weight': np.zeros((1, 16, 1, 1, 1), np.float32)})
            else:
                channels = 32 if 'flux2' in asset.filename else 16
                data = save({'decoder.conv_in.weight': np.zeros((1, channels, 1, 1), np.float32)})
            self.content[asset.url] = data
            return replace(asset, size=len(data), sha256=sha256(data).hexdigest())

        catalog = {key: tuple(map(fixture, assets)) for key, assets in downloads.CATALOG.items()}
        for context in (patch.dict(downloads.CATALOG, catalog),
                        patch.object(downloads, 'QWEN3_INSTRUCT', fixture(downloads.QWEN3_INSTRUCT))):
            context.start()
            self.addCleanup(context.stop)

    def test_each_shared_asset_transfers_only_once(self):
        with patch.object(downloads, 'urlopen', side_effect=lambda url, timeout: BytesIO(self.content[url])) as fetch:
            for family in (sd_cpp.Z_IMAGE, sd_cpp.FLUX_KLEIN, sd_cpp.KREA_TURBO, sd_cpp.FLUX3_KLEIN):
                downloads.download_model(self.config, family, Mock())
                names = [name for _, name, _ in downloads.model_files(self.config, family)]
                self.assertTrue(all(path.is_file() for path in split.resolve(self.config, names, family)))
                self.assertEqual(downloads.download_model(self.config, family, Mock()), 0)
            urls = [call.args[0] for call in fetch.call_args_list]
            self.assertEqual(len(urls), 9)  # Four checkpoints, two encoders, three VAEs.
            self.assertEqual(len(set(urls)), len(urls))

    def test_renamed_nested_encoder_is_verified_and_usable(self):
        asset = downloads.CATALOG[sd_cpp.FLUX_KLEIN][1]
        name = Path('nested') / 'my encoder.gguf'
        path = self.shared / name
        path.parent.mkdir(parents=True)
        data = self.content[asset.url]
        path.write_bytes(data)
        for family in (sd_cpp.FLUX_KLEIN, sd_cpp.Z_IMAGE):
            installed = list(downloads.model_files(self.config, family))[1][1]
            self.assertEqual(installed, str(name))
            self.assertEqual(split.resolve_file(self.config.paths_text_encoders, installed, 1, family), path)
        self.assertFalse(split.choices(self.config, sd_cpp.FLUX3_KLEIN)[1])
        path.unlink()
        path.write_bytes(data[:-1] + b'?')
        downloads._file_digest.cache_clear()
        self.assertFalse(split.choices(self.config, sd_cpp.FLUX_KLEIN)[1])

    def test_incomplete_copy_does_not_hide_a_complete_shared_encoder(self):
        family = sd_cpp.FLUX_KLEIN
        asset = downloads.CATALOG[family][1]
        local, shared = self.config.paths_text_encoders
        local.mkdir()
        shared.mkdir()
        (local / asset.filename).write_bytes(self.content[asset.url][:-1])
        (shared / asset.filename).write_bytes(self.content[asset.url])
        _, installed, path = list(downloads.model_files(self.config, family))[1]
        self.assertEqual(installed, asset.filename)
        self.assertEqual(path, shared / asset.filename)
        self.assertEqual(split.resolve_file([local, shared], installed, 1, family), path)

    def test_invalid_preferred_encoder_is_never_selected(self):
        family = sd_cpp.Z_IMAGE
        local = self.config.paths_text_encoders[0]
        self.config.paths_text_encoders = [local]
        local.mkdir()
        preferred = downloads.QWEN3_INSTRUCT
        valid = downloads.CATALOG[family][1]
        data = self.content[preferred.url]
        (local / valid.filename).write_bytes(self.content[valid.url])
        for damaged in (data[:-1], data[:-1] + b'?'):
            with self.subTest(size=len(damaged)):
                (local / preferred.filename).write_bytes(damaged)
                self.assertEqual(split.choices(self.config, family)[1], [valid.filename])
                self.assertEqual(list(downloads.model_files(self.config, family))[1][1], valid.filename)
                with self.assertRaises(sd_cpp.BackendError):
                    split.resolve_file([local], preferred.filename, 1, family)

    def test_refresh_scans_each_directory_once_and_sees_new_files(self):
        asset = downloads.CATALOG[sd_cpp.FLUX_KLEIN][1]
        self.shared.mkdir()
        self.assertFalse(split.scan(self.config)[sd_cpp.FLUX_KLEIN][1])
        (self.shared / asset.filename).write_bytes(self.content[asset.url])
        with patch.object(os, 'scandir', wraps=os.scandir) as walk:
            index = split.scan(self.config)
            for family in downloads.CATALOG:
                list(downloads.model_files(self.config, family, index))
                split.choices(self.config, family, index)
            self.assertEqual(walk.call_count, 4)
        for family in (sd_cpp.Z_IMAGE, sd_cpp.FLUX_KLEIN):
            self.assertIn(asset.filename, index[family][1])

    def test_refresh_skips_unrelated_weights_and_reads_shared_encoder_once(self):
        self.shared.mkdir()
        asset = downloads.CATALOG[sd_cpp.FLUX_KLEIN][1]
        (self.shared / 'renamed.gguf').write_bytes(self.content[asset.url])
        for i in range(25):
            (self.shared / f'unrelated-{i}.gguf').write_bytes(b'other')
        with patch.object(downloads, 'file_signature', wraps=downloads.file_signature) as signature, \
                patch.object(downloads, '_digest', wraps=downloads._digest) as digest:
            index = split.scan(self.config)
        signature.assert_called_once()
        digest.assert_called_once()
        for family in (sd_cpp.Z_IMAGE, sd_cpp.FLUX_KLEIN):
            self.assertEqual(list(index[family][1]), ['renamed.gguf'])

    def test_in_place_copy_retaining_mtime_invalidates_both_caches(self):
        from modules.sd_cpp_session import identity
        self.shared.mkdir()
        path = self.shared / 'large.gguf'
        path.write_bytes(bytes(1024 * 1024))
        signature = downloads.file_signature(path)
        key = identity(path)
        with patch.object(model_signature, 'digest_path', return_value=self.shared / 'digest'):
            expected = downloads._file_digest(path, signature)
            time.sleep(.025)
            with path.open('r+b') as f:
                f.seek(512 * 1024)
                f.write(b'?')
            os.utime(path, ns=(signature[1], signature[1]))
            updated = downloads.file_signature(path)
            self.assertEqual(updated[:2], signature[:2])
            self.assertNotEqual(key, identity(path))
            self.assertNotEqual(downloads._file_digest(path, updated), expected)
            downloads._file_digest.cache_clear()
            self.assertNotEqual(downloads._file_digest(path, updated), expected)

    def test_optional_downloads_reject_empty_and_equal_size_corruption(self):
        def fixture(asset):
            return replace(asset, size=3, sha256=sha256(b'abc').hexdigest())

        self.config.path_controlnet = self.shared
        self.config.path_clip_vision = self.shared
        self.config.paths_loras = [self.shared]
        self.shared.mkdir()
        controls = {key: (name, fixture(asset)) for key, (name, asset) in downloads.CONTROL_FILES.items()}
        refs = tuple((folder, name, fixture(asset)) for folder, name, asset in downloads.SD_REFERENCE_FILES)
        with patch.dict(downloads.CONTROL_FILES, controls), patch.object(downloads, 'SD_REFERENCE_FILES', refs), \
                patch.object(downloads, 'SEEDVR_FILES', tuple(map(fixture, downloads.SEEDVR_FILES))), \
                patch.dict(os.environ, {'FOOOCUS_CPP_LEGACY_ASSETS': str(self.shared / 'legacy')}):
            checks = [lambda k=k: downloads.control_location(self.config, k) for k in controls]
            checks += [lambda f=f, n=n: downloads.reference_asset_location(self.config, f, n) for f, n, _ in refs]
            checks += [lambda i=i: downloads.seedvr_location(self.config, i) for i in range(2)]
            for locate in checks:
                path, _ = locate()
                path.parent.mkdir(parents=True, exist_ok=True)
                for data in (b'', b'xyz', b'abc'):
                    path.write_bytes(data)
                    self.assertEqual(locate()[1], path if data == b'abc' else None)
            target, _ = checks[0]()
            legacy = self.shared / 'legacy' / target.name
            legacy.parent.mkdir()
            target.replace(legacy)
            self.assertEqual(checks[0](), (target, legacy))
            legacy.write_bytes(b'xyz')
            self.assertIsNone(checks[0]()[1])

    def test_renamed_nested_checkpoint_is_verified_by_size_and_digest(self):
        self.config.paths_checkpoints = [self.shared.parent / 'local', self.shared]
        family = next(iter(downloads.CHECKPOINTS))
        original = downloads.CHECKPOINTS[family][0][1]
        asset = replace(original, size=3, sha256=sha256(b'abc').hexdigest())
        target = self.config.paths_checkpoints[0] / family / asset.filename
        nested = self.shared / 'portrait' / 'nested' / ('renamed' + Path(asset.filename).suffix)
        nested.parent.mkdir(parents=True)
        for data in (b'wrong size', b'xyz', b'abc'):
            nested.write_bytes(data)
            with patch.object(downloads, '_digest', wraps=downloads._digest) as digest:
                self.assertEqual(downloads.checkpoint_location(self.config, family, asset),
                                 (target, nested if data == b'abc' else None))
                self.assertEqual(digest.call_count, int(len(data) == 3))
        target.parent.mkdir(parents=True)
        target.write_bytes(b'abc')
        with patch.object(split, 'weight_entries', side_effect=AssertionError('unexpected walk')):
            self.assertEqual(downloads.checkpoint_location(self.config, family, asset), (target, target))

    def test_seedvr_reuses_renamed_verified_model_and_vae(self):
        assets = [replace(asset, size=3, sha256=sha256(data).hexdigest())
                  for asset, data in zip(downloads.SEEDVR_FILES, (b'abc', b'def'))]
        with patch.object(downloads, 'SEEDVR_FILES', assets):
            for slot, data in enumerate((b'abc', b'def')):
                root = self.config.path_vae if slot else self.config.paths_diffusion_models[0]
                target = root / 'SeedVR2' / assets[slot].filename
                nested = root / 'restoration' / 'renamed.safetensors'
                nested.parent.mkdir(parents=True)
                nested.write_bytes(data)
                self.assertEqual(downloads.seedvr_location(self.config, slot), (target, nested))

    def test_verified_fallback_directories_avoid_upscaler_and_reference_redownloads(self):
        self.config.path_upscale_models = self.shared
        self.config.path_clip_vision = self.shared
        first = self.shared.parent / 'host'
        second = self.shared.parent / 'legacy'
        upscaler = replace(downloads.FOOOCUS_UPSCALER, size=3, sha256=sha256(b'abc').hexdigest())
        vision = replace(downloads.SD_REFERENCE_FILES[0][2], size=3, sha256=sha256(b'abc').hexdigest())
        refs = (('clip_vision', 'clip_vision_vit_h.safetensors', vision),)
        alias = 'clip_vision_h.safetensors'
        for root, data in ((first, b'xyz'), (second, b'abc')):
            root.mkdir()
            (root / upscaler.filename).write_bytes(data)
            (root / alias).write_bytes(data)
        env = {'FOOOCUS_CPP_LEGACY_ASSETS': os.pathsep.join(map(str, (first, second)))}
        with patch.dict(os.environ, env), patch.object(downloads, 'SD_REFERENCE_FILES', refs), \
                patch.object(downloads, 'FOOOCUS_UPSCALER', upscaler), patch.object(downloads, 'urlopen') as fetch:
            self.assertEqual(downloads.installed_upscaler(self.shared), second / upscaler.filename)
            self.assertEqual(downloads.reference_asset_location(self.config, *refs[0][:2]),
                             (self.shared / refs[0][1], second / alias))
            downloads.download_upscaler(self.config, Mock())
            fetch.assert_not_called()
            self.assertFalse(self.shared.exists())

    def test_same_format_reference_alias_is_hash_checked(self):
        from modules import sd_cpp_ip

        asset = replace(downloads.SD_REFERENCE_FILES[0][2], size=3, sha256=sha256(b'abc').hexdigest())
        refs = (('clip_vision', 'clip_vision_vit_h.safetensors', asset),)
        self.config.path_clip_vision = self.shared
        self.shared.mkdir()
        alias = self.shared / 'clip_vision_h.safetensors'
        with patch.object(downloads, 'SD_REFERENCE_FILES', refs), \
                patch.dict(os.environ, {'FOOOCUS_CPP_LEGACY_ASSETS': ''}):
            alias.write_bytes(b'xyz')
            self.assertIsNone(downloads.reference_asset_location(
                self.config, 'clip_vision', 'clip_vision_vit_h.safetensors')[1])
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp_ip._installed(self.shared, 'clip_vision_vit_h.safetensors', alias.name)
            alias.write_bytes(b'abc')
            self.assertEqual(downloads.reference_asset_location(
                self.config, 'clip_vision', 'clip_vision_vit_h.safetensors')[1], alias)
            self.assertEqual(sd_cpp_ip._installed(
                self.shared, 'clip_vision_vit_h.safetensors', alias.name), alias.resolve())

    def test_disk_digest_cache_survives_restart_and_detects_replacement(self):
        self.shared.mkdir()
        path = self.shared / 'large.gguf'
        path.write_bytes(bytes(1024 * 1024))
        signature = downloads.file_signature(path)
        with patch.object(model_signature, 'digest_path', return_value=self.shared / 'digest'):
            expected = downloads._file_digest(path, signature)
            downloads._file_digest.cache_clear()
            with patch.object(downloads.hashlib, 'sha256', side_effect=AssertionError('rehashed')):
                self.assertEqual(downloads._file_digest(path, signature), expected)
            other = self.shared / 'replacement'
            other.write_bytes(b'?' * signature[0])
            other.replace(path)
            self.assertNotEqual(downloads._file_digest(path, downloads.file_signature(path)), expected)

    def test_atomicchat_optional_variants_and_shared_libraries(self):
        family = sd_cpp.FLUX3_KLEIN
        variants = downloads.ATOMICCHAT_ENCODERS
        self.assertEqual(list(variants), ['AD-Q4_K', 'AD-Q6_K', 'Q8_0', 'BF16'])
        self.assertEqual(downloads.CATALOG[family][1].filename, downloads.QWEN3_VL_4B.filename)
        stock = downloads.CATALOG[family][1]
        self.shared.mkdir()
        (self.shared / stock.filename).write_bytes(self.content[stock.url])
        assets = {}
        for variant, asset in variants.items():
            data = self.content[stock.url] + variant.encode()
            self.content[asset.url] = data
            assets[variant] = replace(asset, size=len(data), sha256=sha256(data).hexdigest())
        with patch.object(downloads, 'ATOMICCHAT_ENCODERS', assets):
            for variant, asset in assets.items():
                target, existing = downloads.encoder_location(self.config, asset)
                self.assertIsNone(existing)
                self.assertEqual(target, self.config.paths_text_encoders[0] / asset.filename)
                with patch.object(downloads, 'urlopen', return_value=BytesIO(self.content[asset.url])):
                    downloads.download_one(asset, target, Mock())
                self.assertEqual(downloads.encoder_location(self.config, asset), (target, target))
                names = split.choices(self.config, family)[1]
                self.assertEqual(names[0], stock.filename)
                self.assertIn(asset.filename, names)
                nested = self.shared / 'nested' / (variant + '.gguf')
                nested.parent.mkdir(exist_ok=True)
                target.replace(nested)
                self.assertEqual(downloads.encoder_location(self.config, asset), (target, nested))
                self.assertIn(str(nested.relative_to(self.shared)), split.choices(self.config, family)[1])
            self.assertFalse(split.choices(self.config, sd_cpp.FLUX_KLEIN)[1])
            self.assertFalse(split.choices(self.config, sd_cpp.Z_IMAGE)[1])

    def test_instruct_is_valid_for_z_image_only(self):
        asset = downloads.QWEN3_INSTRUCT
        self.shared.mkdir()
        (self.shared / asset.filename).write_bytes(self.content[asset.url])
        for family in downloads.CATALOG:
            installed = list(downloads.model_files(self.config, family))[1][1]
            self.assertEqual(installed, asset.filename if family == sd_cpp.Z_IMAGE else None)

    def test_each_download_rechecks_only_its_own_directories(self):
        family = sd_cpp.FLUX3_KLEIN
        with patch.object(split, '_weight_candidates', wraps=split._weight_candidates) as candidates, \
                patch.object(downloads, 'urlopen', side_effect=lambda url, timeout: BytesIO(self.content[url])):
            downloads.download_model(self.config, family, Mock())
            expected = [(Path(root).resolve(), slot) for slot, roots in enumerate(split.model_folders(self.config))
                        for root in roots]
            self.assertEqual([call.args[:2] for call in candidates.call_args_list], expected * 2)
            candidates.reset_mock()
            _, installed, path = downloads.model_file(self.config, family, 1)
            self.assertEqual(installed, downloads.CATALOG[family][1].filename)
            self.assertTrue(path.is_file())
            self.assertEqual([call.args[:2] for call in candidates.call_args_list],
                             [(root, 1) for root in self.config.paths_text_encoders])

    def test_copy_during_checkpoint_transfer_skips_encoder(self):
        family = sd_cpp.FLUX_KLEIN
        model, encoder, vae = downloads.CATALOG[family]

        def fetch(url, timeout):
            if url == model.url:
                self.shared.mkdir()
                (self.shared / encoder.filename).write_bytes(self.content[encoder.url])
            return BytesIO(self.content[url])

        with patch.object(downloads, 'urlopen', side_effect=fetch) as remote:
            self.assertEqual(downloads.download_model(self.config, family, Mock()), model.size + vae.size)
            self.assertEqual([call.args[0] for call in remote.call_args_list], [model.url, vae.url])
