"""Local model setup tests using small fixtures and no network or GPU."""
import ast
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import time
from struct import pack
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from safetensors.numpy import save_file

from modules import classic_source, sd_cpp, sd_cpp_downloads as downloads, sd_cpp_ip, sd_cpp_split as split
from modules.sd_cpp_session import prepare


class ModelSetup(unittest.TestCase):
    def test_large_header_results_are_cached_per_file_and_requirement(self):
        import safetensors
        from modules import model_signature
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, FOOOCUS_CPP_PROFILE='0'):
            root = Path(temp)
            model = root / 'base.safetensors'
            vae = root / 'custom.safetensors'
            filler = np.zeros(1024 * 1024, np.uint8)
            save_file({'model.diffusion_model.input_blocks.1.1.attn2.to_k.weight': np.zeros((1, 768)),
                       'cond_stage_model.transformer.x': filler, 'first_stage_model.decoder.x': np.zeros(1)}, model)
            save_file({'encoder.data': filler, 'decoder.data': np.zeros(1)}, vae)
            with patch.object(safetensors, 'safe_open', wraps=safetensors.safe_open) as opened:
                for _ in range(2):
                    self.assertTrue(sd_cpp.local_checkpoint(model.name, [root])[1])
                    self.assertEqual(sd_cpp.resolve_vae(vae.name, root), vae.resolve())
                self.assertEqual(opened.call_count, 2)
                with self.assertRaises(sd_cpp.BackendError):
                    sd_cpp.local_checkpoint(model.name, [root], encoder=True)
                with patch.dict(os.environ, FOOOCUS_CPP_PROFILE='1'), \
                        patch('modules.sd_cpp_profile.report_weights') as report:
                    sd_cpp.local_checkpoint(model.name, [root])
                    report.assert_called_once()

            # An in-place copy may preserve size, file ID and last-write time.
            signature = model_signature.file_signature(vae)
            time.sleep(.025)
            with vae.open('r+b') as out:
                data = out.read(256)
                self.assertIn(b'decoder.data', data)
                out.seek(0)
                out.write(data.replace(b'decoder.data', b'invalid.data'))
            os.utime(vae, ns=(signature[1], signature[1]))
            with self.assertRaisesRegex(sd_cpp.BackendError, 'both encoder and decoder'):
                sd_cpp.resolve_vae(vae.name, root)
            model.unlink()
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp.local_checkpoint(model.name, [root])

    def test_split_header_reuse_and_refresh_on_replacement(self):
        import safetensors
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = SimpleNamespace(paths_diffusion_models=[root / 'models'], paths_text_encoders=[root],
                                     path_vae=root / 'vae')
            shared = root / 'qwen3-4b-custom.safetensors'
            save_file({'embed_tokens.weight': np.zeros((256, 2560), np.float16)}, shared)
            with patch.object(safetensors, 'safe_open', wraps=safetensors.safe_open) as opened:
                for _ in range(2):
                    index = split.scan(config)
                    for backend in (sd_cpp.Z_IMAGE, sd_cpp.FLUX_KLEIN):
                        self.assertIn(shared.name, index[backend][1])
                        self.assertEqual(split.resolve_file([root], shared.name, 1, backend), shared.resolve())
                self.assertEqual(opened.call_count, 1)
            replacing = root / 'new'
            save_file({'embed_tokens.weight': np.zeros((2560, 256), np.float16)}, replacing)
            replacing.replace(shared)
            self.assertFalse(split.scan(config)[sd_cpp.Z_IMAGE][1])
            with self.assertRaisesRegex(sd_cpp.BackendError, 'Incompatible'):
                split.resolve_file([root], shared.name, 1, sd_cpp.FLUX_KLEIN)

    def test_split_lora_menus_preserve_relative_paths_order_and_case(self):
        names = ['flux.2/sub/Style.safetensors', 'FLUX.3/a.safetensors', 'FLUX.2/b.SAFETENSORS',
                 './FLUX.2/c.safetensors', 'flux.2/d.gguf', 'FLUX.2/.safetensors',
                 'FLUX.2 extra/a.safetensors', 'SDXL/FLUX.2/e.safetensors', 'flux.2.safetensors']
        self.assertEqual(split.lora_choices(names, sd_cpp.FLUX_KLEIN), [names[i] for i in [0, 2, 3]])
        self.assertEqual(split.lora_choices(names, sd_cpp.FLUX3_KLEIN), [names[1]])

    def test_family_folders_and_catalog_discovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = SimpleNamespace(
                paths_checkpoints=[root / 'checkpoints'], paths_loras=[root / 'loras'],
                paths_diffusion_models=[root / 'diffusion_models'],
                paths_text_encoders=[root / 'text_encoders'], path_vae=root / 'vae')
            split.prepare_model_folders(config)
            split.prepare_model_folders(config)
            families = {'FLUX.2', 'FLUX.3', 'Z-Image', 'Krea 2 Turbo'}
            for directory, expected in (
                ('checkpoints', {'SDXL', 'SD15'}),
                ('diffusion_models', families),
                ('loras', families | {'SDXL', 'SD15'}),
            ):
                self.assertEqual({p.name for p in (root / directory).iterdir() if p.is_dir()}, expected)

            backend = sd_cpp.FLUX_KLEIN
            asset, installed, target = next(downloads.model_files(config, backend))
            self.assertIsNone(installed)
            self.assertEqual(target, root / 'diffusion_models' / 'FLUX.2' / asset.filename)
            contents = pack('<4sIQQ', b'GGUF', 3, 1, 0) + bytes(25)
            legacy = target.parent.parent / target.name
            target.write_bytes(contents)
            with patch.dict(downloads.CATALOG, {backend: (replace(asset, size=len(contents) + 1), *downloads.CATALOG[backend][1:])}):
                self.assertIsNone(next(downloads.model_files(config, backend))[1])
            with patch.dict(downloads.CATALOG, {backend: (replace(asset, size=len(contents), sha256=sha256(contents).hexdigest()),
                                                          *downloads.CATALOG[backend][1:])}):
                self.assertEqual(next(downloads.model_files(config, backend))[1],
                                 str(target.relative_to(target.parent.parent)))
                target.replace(legacy)
                self.assertEqual(next(downloads.model_files(config, backend))[1], legacy.name)

    def test_community_downloads_land_in_the_matching_model_and_lora_folders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = SimpleNamespace(paths_loras=[root / 'loras', root / 'shared-loras'],
                                     paths_diffusion_models=[root / 'diffusion_models'],
                                     paths_text_encoders=[root / 'text_encoders'], path_vae=root / 'vae')
            filenames = set()
            for entry in downloads.COMMUNITY:
                target, installed = downloads.community_file(config, entry)
                self.assertFalse(installed)
                self.assertEqual(len(entry.file.sha256), 64)
                self.assertNotIn(target, filenames)
                filenames.add(target)
                relative = Path(split.LORA_FOLDERS[entry.backend]) / entry.filename
                if entry.lora_name:
                    self.assertEqual(target, root / 'loras' / relative)
                    self.assertEqual(split.lora_choices([str(relative)], entry.backend), [str(relative)])
                else:
                    self.assertEqual(target, root / 'diffusion_models' / relative)
                    old_path = target.parent.parent / entry.filename
                    old_path.parent.mkdir(exist_ok=True)
                    old_path.write_bytes(b'model')
                    existing = replace(entry, file=replace(entry.file, size=5, sha256=sha256(b'model').hexdigest()))
                    self.assertEqual(downloads.community_file(config, existing), (old_path, True))
                    old_path.unlink()
                    self.assertTrue(split._matches(entry.filename, 0, entry.backend))
                with patch.object(downloads, '_download_assets') as transfer:
                    downloads.download_community(config, entry, Mock())
                self.assertEqual(transfer.call_args.args[0], [(entry.file, target)])
            entry = downloads.COMMUNITY[0]
            contents = b'weight fixture'
            entry = replace(entry, file=replace(entry.file, size=len(contents), sha256=sha256(contents).hexdigest()))
            relative = Path(split.LORA_FOLDERS[entry.backend]) / entry.filename
            duplicate = root / 'shared-loras' / relative
            duplicate.parent.mkdir(parents=True)
            duplicate.write_bytes(contents)
            with patch.object(downloads, '_download_assets') as transfer:
                downloads.download_community(config, entry, Mock())
            self.assertEqual(transfer.call_args.args[0], [])

    def test_classic_checkpoints_use_family_folders_and_reuse_flat_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = SimpleNamespace(paths_checkpoints=[root / 'checkpoints', root / 'shared'])
            for family, entries in downloads.CHECKPOINTS.items():
                for title, asset in entries:
                    with self.subTest(model=title):
                        self.assertEqual(len(asset.revision), 40)
                        self.assertEqual(len(asset.sha256), 64)
                        content = asset.filename.encode()
                        fixture = replace(asset, size=len(content), sha256=sha256(content).hexdigest())
                        target, existing = downloads.checkpoint_location(config, family, fixture)
                        self.assertEqual(target, root / 'checkpoints' / family / asset.filename)
                        self.assertIsNone(existing)
                        flat = root / 'shared' / asset.filename
                        flat.parent.mkdir(exist_ok=True)
                        flat.write_bytes(content)
                        self.assertEqual(downloads.checkpoint_location(config, family, fixture), (target, flat))

    def test_confirmed_download_replaces_only_a_verified_unchanged_file(self):
        asset = downloads.Download('example/model', 'commit', 'model.safetensors', 3, sha256(b'new').hexdigest())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / asset.filename
            path.write_bytes(b'old')
            approved = downloads.replacement_signature(path)
            with patch.object(downloads, 'urlopen', return_value=BytesIO(b'bad')):
                with self.assertRaisesRegex(sd_cpp.BackendError, 'verification failed'):
                    downloads.download_one(asset, path, Mock(), replace_signature=approved)
            self.assertEqual(path.read_bytes(), b'old')
            self.assertEqual(list(path.parent.iterdir()), [path])

            def change_during_transfer(*_, **__):
                path.write_bytes(b'changed elsewhere')
                return BytesIO(b'new')

            with patch.object(downloads, 'urlopen', side_effect=change_during_transfer):
                with self.assertRaisesRegex(sd_cpp.BackendError, 'changed during download'):
                    downloads.download_one(asset, path, Mock(), replace_signature=approved)
            self.assertEqual(path.read_bytes(), b'changed elsewhere')
            approved = downloads.replacement_signature(path)
            with patch.object(downloads, 'urlopen', return_value=BytesIO(b'new')):
                self.assertEqual(downloads.download_one(asset, path, Mock(), replace_signature=approved), 3)
            self.assertEqual(path.read_bytes(), b'new')

    def test_explicit_download_checks_bytes_and_preserves_existing_files(self):
        content = b'model fixture'
        file = downloads.Download('example/model', 'a', 'test.gguf', len(content), sha256(content).hexdigest())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / file.filename
            with patch.object(downloads, 'urlopen', return_value=BytesIO(content)) as remote:
                with self.assertRaisesRegex(sd_cpp.BackendError, 'verification failed'):
                    downloads._download_file(replace(file, sha256='wrong'), path, Mock())
                self.assertEqual(list(path.parent.iterdir()), [])
                remote.return_value = BytesIO(content)
                downloads._download_file(file, path, Mock())
                self.assertEqual(path.read_bytes(), content)
                with self.assertRaisesRegex(sd_cpp.BackendError, 'already exists'):
                    downloads._download_file(file, path, Mock())
                self.assertEqual(remote.call_count, 2)

    def test_legacy_requires_explicit_download(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(classic_source, 'urlopen') as remote:
            with self.assertRaisesRegex(ValueError, 'Install'):
                classic_source.sources(Path(temp), None)
            remote.assert_not_called()
            remote.return_value = BytesIO(b'fake zip')
            with patch.object(classic_source, 'unpack', return_value={'launch.py': b'pass'}):
                classic_source.sources(Path(temp), None, download=True)
                classic_source.sources(Path(temp), None)
            remote.assert_called_once()

    def test_split_render_accepts_masks_and_loras_with_model_specific_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, encoder, vae, adapter = [root / n for n in ('model.gguf', 'encoder.gguf', 'vae.safetensors',
                                                                'style.safetensors')]
            for p in (model, encoder, vae, adapter):
                p.touch()
            pixels = np.zeros((64, 80, 3), np.uint8)
            mask = np.full((64, 80), 255, np.uint8)
            for backend, (steps, scheduler) in sd_cpp.SPLIT_BACKENDS.items():
                with self.subTest(backend=backend):
                    req = sd_cpp.RenderRequest(
                        model, 'new sky', '', 80, 64, 42, steps, 1., 'euler', scheduler, 1,
                        vae=vae, llm=encoder, split_backend=backend, init_image=pixels, mask=mask,
                        strength=.7, loras=((adapter, .65),), reuse=True)
                    command = req.arguments()
                    self.assertIn('--mask', command)
                    self.assertIn('--lora-model-dir', command)
                    self.assertIn('<lora:style.safetensors:0.65>', req.cli_prompt())
                    _, job = prepare(model, req, True, False)
                    self.assertTrue(job['masked'])
                    self.assertEqual(job['image']['loras'], [(str(adapter.resolve()), .65)])
                    self.assertEqual(job['image']['sample.steps'], int(command[command.index('--steps') + 1]))
                    self.assertEqual(job['image']['sample.scheduler'], 'flux2' if backend == sd_cpp.FLUX_KLEIN else 'discrete')
                    if backend in (*sd_cpp.FLUX_BACKENDS, sd_cpp.Z_IMAGE):
                        masked_cli = replace(req, references=(pixels,))
                        self.assertIn('--ref-image', masked_cli.arguments())
                        self.assertTrue(masked_cli.can_reuse)
                        with self.assertRaises(sd_cpp.BackendError):
                            replace(masked_cli, mask=None).arguments()
                    else:
                        with self.assertRaises(sd_cpp.BackendError):
                            replace(req, references=(pixels,)).arguments()

    def test_classic_masked_reference_uses_matching_ip_adapter_in_same_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'base.safetensors'
            key = 'model.diffusion_model.input_blocks.0.0.weight'
            save_file({key: np.zeros((1, 4, 3, 3), np.float32)}, str(model))
            config = SimpleNamespace(path_controlnet=root, path_clip_vision=root)
            pixels = np.full((64, 80, 3), 91, np.uint8)
            mask = np.full((64, 80), 255, np.uint8)
            fixtures = tuple((folder, name, replace(asset, size=6, sha256=sha256(b'weight').hexdigest()))
                             for folder, name, asset in downloads.SD_REFERENCE_FILES)
            catalog = patch.object(downloads, 'SD_REFERENCE_FILES', fixtures)
            catalog.start()
            self.addCleanup(catalog.stop)
            (root / 'clip_vision_vit_h.safetensors').write_bytes(b'weight')
            for sd1, family, stem in ((False, 'sdxl', 'ip-adapter-plus_sdxl_vit-h'),
                                      (True, 'sd1', 'ip-adapter-plus_sd15')):
                with self.subTest(family=family):
                    base = sd_cpp.RenderRequest(model, 'new sky', '', 80, 64, 42, 4, 4., 'euler', 'normal', 1,
                                                sd1=sd1, init_image=pixels, mask=mask, strength=.7, reuse=True)
                    self.assertIsNone(sd_cpp_ip.masked_reference(config, base))
                    adapter = root / (stem + '.safetensors')
                    adapter.write_bytes(b'weight')
                    guide = sd_cpp_ip.masked_reference(config, base)(pixels)
                    request = replace(base, image_prompts=guide)
                    self.assertFalse(request.can_reuse)
                    self.assertIn('ip.dgl', request.arguments())
                    script = guide.program(request, {adapter: adapter}, preview=False)
                    self.assertIn(f'family = "{family}"', script)
                    self.assertIn('image::load("init.png")', script)
                    self.assertIn('image::load("mask.png")', script)
                    self.assertIn('ip_adapter::apply', script)
                    self.assertIn('base = base, denoise_mask = denoise_mask', script)
                    self.assertIn('steps = 5', script)
            save_file({key: np.zeros((1, 9, 3, 3), np.float32)}, str(model))
            self.assertIsNone(sd_cpp_ip.masked_reference(config, base))

    def test_small_upscale_preserves_the_scale_of_the_saved_image(self):
        from modules import flags

        path = Path(sd_cpp.__file__).with_name('sd_cpp_images.py')
        function = next(node for node in ast.parse(path.read_bytes()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'vary_or_upscale')

        def resize(image, width, height):
            return np.asarray(Image.fromarray(image).resize((width, height)))

        environment = dict(flags=flags, Path=Path, BackendError=sd_cpp.BackendError,
                           HWC3=lambda image: image, get_shape_ceil=lambda *_: 896,
                           _resize=lambda image, size: resize(image, size, size),
                           _align=lambda image: image, resample_image=resize,
                           Edit=lambda mode, image, strength, **kwargs: SimpleNamespace(
                               mode=mode, image=image, strength=strength, **kwargs),
                           tiles=SimpleNamespace(get_upscale_factor=lambda mode: 1.5 if '1.5' in mode else 2,
                                                 is_tiled_detail_upscale=lambda mode: 'tiled' in mode))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), environment)
        job = SimpleNamespace(overwrite_upscale_strength=-1, warn=Mock())
        image = np.zeros((164, 220, 3), np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            normal = environment['vary_or_upscale'](job, image, flags.upscale_15, temp)
            self.assertEqual(normal.image.shape[:2], (1024, 1024))
            self.assertEqual(normal.output_shape, (246, 330))
            tiled = environment['vary_or_upscale'](job, image, flags.upscale_tiled_detail, temp)
            self.assertTrue(tiled.tiled)
            self.assertEqual(tiled.image.shape[:2], (328, 440))
            self.assertEqual(tiled.output_shape, (328, 440))

    def test_base_model_sections_emit_strings_gradio_can_preserve(self):
        from modules import model_families
        source = Path(sd_cpp.__file__).parents[1] / 'webui.py'
        func = next(n for n in ast.walk(ast.parse(source.read_bytes())) if isinstance(n, ast.FunctionDef)
                    and n.name == 'base_model_choices')
        config = SimpleNamespace(model_filenames=['portrait.safetensors', 'sd15.safetensors', 'old.ckpt'], paths_checkpoints=[])
        scope = dict(sd_cpp=sd_cpp, sd_cpp_split=split, model_families=model_families,
                     modules=SimpleNamespace(config=config), args_manager=SimpleNamespace(args=SimpleNamespace(sd_cpp='cli')),
                     external_api=SimpleNamespace(API_BASE_MODEL='Other via API'))
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(source), 'exec'), scope)
        def detect(name, _):
            return model_families.FAMILY_SD1 if name == 'sd15.safetensors' else model_families.FAMILY_SDXL
        with patch.object(model_families, 'detect_model_family', side_effect=detect), \
                patch.object(split, 'choices', return_value=[['model.gguf'], [], []]):
            menu, second = scope['base_model_choices']()
            self.assertEqual(model_families.detect_model_family.call_count, len(config.model_filenames))
            self.assertEqual(split.choices.call_count, len(sd_cpp.SPLIT_BACKENDS))
        self.assertIn('old.ckpt', menu)
        self.assertNotIn('old.ckpt', second)
        self.assertNotIn('Other via API', second)
        self.assertIn('sd15.safetensors', second)
        self.assertIn('portrait.safetensors', second)
        self.assertTrue(all(isinstance(value, str) for value in menu))
        self.assertTrue(any(value.startswith(split.HEADING + 'FLUX-based') for value in menu))
        self.assertIn('portrait.safetensors', menu)
        for backend in sd_cpp.SPLIT_BACKENDS:
            choice = split.BASE_PREFIX[backend] + 'model.gguf'
            self.assertIn(choice, menu)
            self.assertIn(choice, second)
            self.assertEqual(split.base_selection(choice), (backend, 'model.gguf'))

    def test_krea_uses_shared_text_encoder_and_optional_vision_for_references(self):
        krea = downloads.CATALOG[sd_cpp.KREA_TURBO]
        self.assertIs(krea[1], downloads.CATALOG[sd_cpp.FLUX3_KLEIN][1])
        self.assertTrue(split._matches(krea[2].filename, 2, sd_cpp.KREA_TURBO))
        self.assertFalse(split._matches(krea[2].filename, 2, sd_cpp.FLUX3_KLEIN))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, llm, vae, adapter, vision = [root / n for n in ('Krea-2-Turbo-Q4_K_M.gguf',
                   'Qwen3VL-4B-Instruct-Q4_K_M.gguf', 'wan_2.1_vae.safetensors', 'edit.safetensors',
                   downloads.KREA_VISION.filename)]
            req = sd_cpp.RenderRequest(model, 'new style', '', 64, 64, 1, 23, 1., 'euler', 'normal', 1,
                                        vae=vae, llm=llm, split_backend=sd_cpp.KREA_TURBO, reuse=True)
            plain = req.arguments()
            self.assertEqual(plain[plain.index('--steps') + 1], '23')
            self.assertNotIn('--llm_vision', plain)
            refs = (np.zeros((64, 64, 3), np.uint8),)
            edit = replace(req, references=refs, loras=((adapter, 1.),))
            with self.assertRaisesRegex(sd_cpp.BackendError, 'projector'):
                edit.arguments()
            edit = replace(edit, vision=vision)
            self.assertFalse(edit.can_reuse)
            command = edit.arguments()
            self.assertEqual(command[command.index('--llm_vision') + 1], str(vision.resolve()))
            self.assertIn('--ref-image', command)
            with self.assertRaisesRegex(sd_cpp.BackendError, 'LoRA'):
                replace(edit, loras=()).arguments()

    def test_flux3_catalog_uses_vl_encoder_and_reuses_flux2_vae(self):
        flux3 = downloads.CATALOG[sd_cpp.FLUX3_KLEIN]
        self.assertEqual(flux3[2], downloads.CATALOG[sd_cpp.FLUX_KLEIN][2])
        self.assertIn('Qwen3VL-4B', flux3[1].filename)
        self.assertTrue(split._matches(flux3[1].filename, 1, sd_cpp.FLUX3_KLEIN))
        self.assertFalse(split._matches(flux3[1].filename, 1, sd_cpp.FLUX_KLEIN))
