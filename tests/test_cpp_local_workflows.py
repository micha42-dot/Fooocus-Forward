"""Check local CPP workflow routing without a GPU or full model weights."""
import ast
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from modules import sd_cpp, sd_cpp_control, sd_cpp_downloads, sd_cpp_ip, sd_cpp_workflows


class LocalWorkflows(unittest.TestCase):
    def request(self):
        return sd_cpp.RenderRequest(Path('base.safetensors'), 'a tree', '', 64, 64, 12, 8,
                                    4.0, 'euler', 'normal', 1)

    def test_sdxl_combines_image_adapter_and_control_map(self):
        guide = sd_cpp_control.Guide(np.zeros((64, 64, 3), np.uint8), Path('pose.safetensors'), .5, .8)
        reference = sd_cpp_ip.Reference(guide.image, Path('plus.safetensors'), 1., .6)
        workflow = sd_cpp_ip.ImagePrompts(Path('vision.safetensors'), None, (reference,), controls=(guide,))
        req = replace(self.request(), image_prompts=workflow)
        self.assertIn('ip.dgl', req.arguments())
        script = workflow.program(req, {reference.adapter: reference.adapter}, False)
        self.assertIn('controlnet::apply(pos1, control0, map0, strength = 0.8', script)
        self.assertIn('controlnet::apply(neg1', script)
        self.assertIn('end_sigma = t_to_sigma(schedule, t = 0.500000)', script)

    def test_z_image_uses_vae_latent_control(self):
        guide = sd_cpp_control.Guide(np.zeros((64, 64, 3), np.uint8), Path('union-lite.safetensors'), 1., .8)
        workflow = sd_cpp_control.ZImageControls((guide,))
        req = replace(self.request(), cfg=1., split_backend=sd_cpp.Z_IMAGE, llm=Path('qwen.gguf'),
                      vae=Path('ae.safetensors'), image_prompts=workflow)
        self.assertIn('ip.dgl', req.arguments())
        script = workflow.program(req, preview=True)
        self.assertIn('tensor::pad(vae_to_dit_latents(vae, enc0), [0, 0, 0, 0, 0, 17])', script)
        self.assertIn('observer = preview()', script)
        with self.assertRaises(sd_cpp.BackendError):
            replace(req, references=(guide.image,)).arguments()

    def test_identity_is_opt_in_and_assigns_scene_before_subject(self):
        refs = tuple(np.zeros((64, 64, 3), np.uint8) for _ in range(2))
        req = replace(self.request(), cfg=1., split_backend=sd_cpp.KREA_TURBO, llm=Path('qwen.gguf'),
                      vae=Path('wan.safetensors'), references=refs, vision=Path('vision.gguf'),
                      loras=((Path(sd_cpp_downloads.KREA_IDENTITY_LORA), 1.),))
        with patch.dict(os.environ, {'FOOOCUS_CPP_RUNTIME_TAG': ''}):
            with self.assertRaisesRegex(sd_cpp.BackendError, 'CPP 1265'):
                req.arguments()
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'FOOOCUS_CPP_RUNTIME_TAG': '7138cbe'}):
            folder = Path(temp)
            self.assertIn('workflow.dgl', req.arguments())
            sd_cpp_workflows.write_identity(folder, req, True)
            text = (folder / 'workflow.dgl').read_text(encoding='utf-8')
            self.assertIn('<image:scene><image:subject>a tree', text)
            self.assertIn('force_ref_timestep_zero = false', text)
            self.assertIn('observer = preview()', text)

            self.assertEqual(req.cpp_scheduler, 'simple')
            self.assertNotIn('tiling = tiling()', text)
            sd_cpp_workflows.write_identity(folder, replace(req, vae_tiling=True), False)
            tiled = (folder / 'workflow.dgl').read_text(encoding='utf-8')
            self.assertIn('scheduler = "simple"', tiled)
            self.assertIn('tiling = tiling()', tiled)
            with patch.dict(os.environ, FOOOCUS_CPP_RUNTIME_TAG='0a45f1e'):
                self.assertIn('workflow.dgl', req.arguments())
                sd_cpp_workflows.write_identity(folder, req, True)
                self.assertEqual((folder / 'workflow.dgl').read_text(encoding='utf-8'), text)

    def test_missing_restore_output_reports_a_backend_error(self):
        with patch.object(sd_cpp_workflows, '_run'):
            with self.assertRaisesRegex(sd_cpp.BackendError, 'readable PNG'):
                sd_cpp_workflows.restore('sd-cli', np.zeros((24, 32, 3), np.uint8),
                                         (Path('model'), Path('vae')), 12, lambda: False, Mock(), Mock())

    def test_seedvr_saves_the_verified_2x_output(self):
        image = np.zeros((24, 32, 3), np.uint8)

        def run(command, directory, *_):
            self.assertIn('workflow.dgl', command)
            script = (directory / 'workflow.dgl').read_text(encoding='utf-8')
            self.assertIn('seedvr2::positive_embedding', script)
            self.assertIn('factor = 2', script)
            Image.new('RGB', (64, 48)).save(directory / 'image.png')

        with patch.object(sd_cpp_workflows, '_run', side_effect=run):
            out = sd_cpp_workflows.restore('sd-cli', image, (Path('model'), Path('vae')), 12,
                                         lambda: False, Mock(), Mock())
        self.assertEqual(out.shape, (48, 64, 3))

    def test_green_canvas_keeps_source_pixels_and_removes_init_mask_from_cli(self):
        source = Path(sd_cpp.__file__).with_name('sd_cpp_images.py')
        method = next(node for node in ast.walk(ast.parse(source.read_bytes()))
                      if isinstance(node, ast.FunctionDef) and node.name == '_green_reference')
        scope = {'replace': replace, 'np': np}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
        pixels = np.full((64, 64, 3), 91, np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[:, 48:] = 255
        req = replace(self.request(), cfg=1., split_backend=sd_cpp.FLUX_KLEIN, scheduler='flux2',
                      llm=Path('qwen.gguf'), vae=Path('flux2.safetensors'), init_image=pixels, mask=mask)
        edit = type('Edit', (), {'padding': None})()
        render = scope['_green_reference'](edit, req, (0, 64, 0, 64))
        np.testing.assert_array_equal(render.references[0][0, 48], [0, 255, 0])
        np.testing.assert_array_equal(render.references[0][:, :48], pixels[:, :48])
        self.assertEqual(pixels[0, 48].tolist(), [91, 91, 91])
        args = render.arguments()
        self.assertIn('--ref-image', args)
        self.assertNotIn('--init-img', args)
        self.assertNotIn('--mask', args)
