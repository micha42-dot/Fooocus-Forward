"""Local CPU contract tests for the CPP SD1 bridge and the detail launcher."""
import ast
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modules import sd_cpp, sd_cpp_detail, sd_cpp_sd1
from modules.sd_cpp_helper import Engine
from modules.sd_cpp_session import prepare


class CppModels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cli = self.root / 'sd-cli.exe'
        self.base = self.root / 'base.safetensors'
        self.sd1 = self.root / 'refiner.safetensors'
        self.host = self.root / 'forward-detail.dll'
        self.dll = self.root / 'stable-diffusion.dll'
        for path in (self.cli, self.base, self.sd1, self.host, self.dll):
            path.touch()
        self.req = sd_cpp.RenderRequest(self.base, 'tree', 'fog', 64, 64, 42, 30, 4,
                                         'dpmpp_2m_sde_gpu', 'karras', 2, reuse=True)
        env = patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_SPEED='int8-spectrum',
                         FOOOCUS_CPP_BATCH_CFG='0', FOOOCUS_CPP_KV='0', FOOOCUS_CPP_CONV_OFF='0',
                         FOOOCUS_CPP_DETAIL_TEST='0')
        env.start()
        self.addCleanup(env.stop)

    def test_skip_at_any_base_and_stage_accounting(self):
        for skipped in range(3):
            with self.subTest(skipped=skipped):
                job, env = self.worker()
                job.image_number = 3
                tasks = [dict(positive=['tree'], negative=['fog'], task_seed=42+i) for i in range(3)]
                env['prepare_prompt_tasks'].return_value = (tasks, [], True)

                def render(cli, req, *args, **kwargs):
                    if not req.sd1 and req.seed == 42 + skipped:
                        job.last_stop = 'skip'
                        raise sd_cpp.Cancelled()
                    return np.zeros((64, 64, 3), np.uint8)

                with patch.object(sd_cpp, 'local_checkpoint', side_effect=[(self.base, False), (self.sd1, True)]), \
                        patch.object(sd_cpp, 'render', side_effect=render), patch.object(sd_cpp, 'report_vram'):
                    env['sd_cpp_handler'](job)
                saved = [call.args[3]['task_seed'] for call in env['save_and_log'].call_args_list]
                self.assertEqual(saved, [42+i for i in range(3) if i != skipped])
                self.assertFalse(job.last_stop)
                stages = env['performance_metrics'].record_stage.call_args_list
                self.assertGreaterEqual(sum(c.args[0] == 'sd_cpp' for c in stages), 5)

    def test_bridge_spills_and_closes(self):
        image = np.full((32, 32, 3), 123, dtype=np.uint8)
        with sd_cpp_sd1.Bridge(image.nbytes) as bridge:
            bridge[0] = bridge[2] = image
            self.assertIs(bridge.pop(0), image)
            self.assertIsNone(bridge.pop(1))
            np.testing.assert_array_equal(bridge.pop(2), image)
        self.assertTrue(bridge.spill.closed)

    def test_attention_without_profiling_and_joint_script(self):
        from modules.sd_cpp_sdxl import refiner_program
        engine = Engine.__new__(Engine)
        engine.profile = False
        for mode, name in [('int8', 'INT8 attention'), ('sage', 'SageAttention')]:
            engine.stats = {}
            engine._log(2, f'Using {name} in the diffusion model'.encode(), None)
            self.assertTrue(engine.stats[mode])
            with patch.dict(os.environ, FOOOCUS_CPP_SPEED=mode + '-spectrum'):
                req = replace(self.req, xl_refiner=self.sd1, xl_switch=24)
                self.assertEqual(refiner_program(req, False).count(f'attn_type = "{mode}"'), 2)

    def test_header_checks(self):
        attn = 'model.diffusion_model.input_blocks.1.1.attn2.to_k.weight'
        data = {attn: 768, 'first_stage_model.decoder.x': 1, 'cond_stage_model.transformer.x': 1}
        reader = SimpleNamespace(keys=data.keys,
                                 get_slice=lambda k: SimpleNamespace(get_shape=lambda: (1, data[k])))
        fake = SimpleNamespace(safe_open=lambda *a, **k: nullcontext(reader))
        with patch.dict(sys.modules, safetensors=fake):
            local = sd_cpp.local_checkpoint
            self.assertEqual(local(self.sd1.name, [self.root]), (self.sd1, True))
            with self.assertRaises(sd_cpp.BackendError):
                local(self.sd1.name, [self.root], encoder=True)
            data['first_stage_model.encoder.x'] = 1
            self.assertTrue(local(self.sd1.name, [self.root], encoder=True)[1])
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp.sdxl_checkpoint(self.sd1.name, [self.root])
            for name in ('../refiner.safetensors', str(self.sd1), 'file.ckpt'):
                with self.assertRaises(sd_cpp.BackendError):
                    local(name, [self.root])
            for dim in (1024, 1280, 2048):
                data[attn] = dim
                with self.assertRaises(sd_cpp.BackendError):
                    local(self.sd1.name, [self.root])
            data.update({'conditioner.embedders.0.foo': 1, 'conditioner.embedders.1.foo': 1})
            self.assertEqual(local(self.base.name, [self.root]), (self.base, False))

    def test_split_schedules_and_options(self):
        for scheduler in ('karras', 'normal', 'sgm_uniform', 'exponential'):
            req = replace(self.req, scheduler=scheduler, loras=((self.base, .4),), vae=self.base)
            for switch in (1, 12, 29):
                first, tail = sd_cpp_sd1.split(req, self.sd1, switch)
                self.assertEqual((first.steps, tail.steps), (switch, 30-switch))
                self.assertEqual((tail.seed, tail.loras, tail.vae, tail.sd1), (43, (), None, True))
                self.assertEqual((first.loras, first.vae), (req.loras, req.vae))
                tail = replace(tail, init_image=np.zeros((64, 64, 3), np.uint8))
                for part in (first, tail):
                    # The SDXL phase keeps the speed experiments (Spectrum from
                    # 12 steps, INT8 below). The SD 1.5 phase keeps stock attention.
                    self.assertEqual(part.speed_mode,
                                     None if part.sd1 else ('int8-spectrum' if part.steps >= 12 else 'int8'))
                    args = part.arguments()
                    levels = prepare(self.dll, part, False, True)[1]['image']['sample.sigmas']
                    self.assertEqual(len(levels), part.steps+1)
                    self.assertEqual(levels[-1], 0)
                    self.assertTrue(np.all(np.diff(levels) < 0))
                    np.testing.assert_allclose(levels, np.fromstring(args[args.index('--sigmas')+1], sep=','))
                self.assertIn('--init-img', tail.arguments())
                self.assertNotIn('--init-img', first.arguments())
        first, tail = sd_cpp_sd1.split(self.req, self.sd1, 12)
        self.assertAlmostEqual(first.split_sigmas[0], 14.61464, places=4)
        self.assertAlmostEqual(tail.split_sigmas[-2], .029167 * 1.4, places=5)
        for switch in (0, 30, 31):
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp_sd1.split(self.req, self.sd1, switch)
        with self.assertRaises(sd_cpp.BackendError):
            sd_cpp_sd1.split(replace(self.req, scheduler='turbo'), self.sd1, 12)

    def test_detail_controls(self):
        task = dict(task_seed=42, positive=['tree'], negative=['fog'])
        pair, _, _ = sd_cpp_detail.classic_pair(([task], [], True))
        self.assertEqual([x['detail_sharpness'] for x in pair], [2, 0])
        with patch.object(sd_cpp_detail, 'library_for', return_value=self.dll):
            tasks, requests = sd_cpp_detail.variants(self.cli, self.req, task, (8, 9))
            for invalid in (dict(steps=4), dict(cfg=1), dict(ucache=True), dict(vae_tiling=True)):
                with self.assertRaises(sd_cpp.BackendError):
                    sd_cpp_detail.variants(self.cli, replace(self.req, **invalid), task, (8, 9))
        self.assertEqual([r.speed_mode for r in requests],
                         [None, 'spectrum', 'sage', 'sage-spectrum', 'int8', 'int8-spectrum', None, None])
        self.assertEqual([r.detail for r in requests[-2:]], [0, 2])
        self.assertEqual(len(set(t['detail_label'] for t in pair+tasks)), 10)
        pair[0]['positive'].append('changed')
        self.assertTrue(all(t['positive'] == ['tree'] and t['task_seed'] == 42 for t in pair[1:] + tasks))
        keys = [prepare(self.host, r, False, True)[0] for r in requests[-2:]]
        self.assertNotEqual(*keys)
        with patch.object(sd_cpp.session, 'render', return_value=None), patch.object(sd_cpp, '_run') as cli:
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp.render(self.cli, requests[-1], lambda: False, Mock())
            cli.assert_not_called()
        engine = Engine.__new__(Engine)
        engine.stats = {}
        engine._log(2, b'Forward detail applied', None)
        self.assertEqual(engine.stats, {'detail_hits': 1})

    def worker(self):
        path = Path(sd_cpp.__file__).with_name('async_worker.py')
        functions = [node for node in ast.walk(ast.parse(path.read_bytes())) if isinstance(node, ast.FunctionDef)
                     and node.name in ('sd_cpp_handler', 'render_cpp_pass', 'apply_overrides')]
        job = SimpleNamespace(renderer=sd_cpp.SD_CPP, input_image_checkbox=False, enhance_checkbox=False,
                              base_model_name=self.base.name, refiner_model_name=self.sd1.name, composition=None,
                              cpp_ucache=False, cpp_tiled_vae=False, performance_selection='Speed',
                              guidance_mode='Standard', freeu_enabled=False, deep_cache_profile='off',
                              tomesd_profile='off', translate_prompts=False, style_selections=[],
                              vae_name='Default', prompt='tree', negative_prompt='fog', image_number=1,
                              disable_seed_increment=False, aspect_ratios_selection='64 64', steps=30,
                              refiner_switch=.4, overwrite_step=-1, overwrite_width=-1, overwrite_height=-1,
                              overwrite_switch=-1, sampler_name='euler', scheduler_name='karras', clip_skip=2,
                              cfg_scale=4., black_out_nsfw=False, warn=Mock(), disable_intermediate_results=False,
                              disable_preview=False, last_stop=False)
        task = dict(positive=['tree'], negative=['fog'], task_seed=42)
        config = SimpleNamespace(paths_checkpoints=[self.root], paths_loras=[self.root], default_black_out_nsfw=False)
        env = dict(sd_cpp=sd_cpp, time=time, modules=SimpleNamespace(config=config), torch=Mock(),
                   Performance=SimpleNamespace(LIGHTNING='L', EXTREME_SPEED='E', has_restricted_features=lambda _: False),
                   external_api=Mock(), parse_composition=lambda _: dict(enabled=False), GUIDANCE_STANDARD='Standard',
                   flags=SimpleNamespace(default_vae='Default'), fooocus_expansion='V2',
                   prepare_prompt_tasks=Mock(return_value=([task], [], True)), apply_patch_settings=Mock(),
                   args_manager=SimpleNamespace(args=SimpleNamespace(sd_cpp=sys.executable)),
                   pipeline=Mock(), inpaint_worker=Mock(), performance_metrics=Mock(), ldm_patched=Mock(),
                   save_and_log=Mock(), yield_result=Mock(), progressbar=Mock())
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), env)
        env['ldm_patched'].modules.model_management.interrupt_processing_mutex = nullcontext()
        loras = patch.object(sd_cpp, 'resolve_loras', return_value=())
        loras.start()
        self.addCleanup(loras.stop)
        return job, env

    def test_worker_z_image_separate_weights_and_metadata(self):
        from modules import sd_cpp_split
        job, env = self.worker()
        job.renderer = sd_cpp.Z_IMAGE
        job.style_selections = ['V2']
        job.loras = [('offset', .1)]
        job.cpp_ucache = True
        job.overwrite_step = 30
        job.cpp_tiled_vae = True
        llm = self.root / 'Qwen3-4B.gguf'
        vae = self.root / 'ae.safetensors'
        job.refiner_model_name = self.sd1.name
        with patch.dict(sys.modules, {'modules.guidance': SimpleNamespace(GUIDANCE_STANDARD='Standard')}):
            sd_cpp_split.configure(job, (self.base.name, llm.name, vae.name))
        env['prepare_prompt_tasks'].return_value[0][0]['negative'] = ['']
        with patch.object(sd_cpp_split, 'resolve', return_value=(self.base, llm, vae)), \
                patch.object(sd_cpp, 'render', return_value=np.zeros((64, 64, 3), np.uint8)) as render, \
                patch.object(sd_cpp, 'report_vram'), patch.object(sd_cpp, 'local_checkpoint') as sd:
            env['sd_cpp_handler'](job)
            sd.assert_not_called()
            self.assertEqual(job.refiner_model_name, 'None')
            self.assertEqual((job.loras, job.style_selections, job.negative_prompt), ([], [], ''))
            request = render.call_args.args[1]
            self.assertEqual((request.llm, request.vae), (llm, vae))
            self.assertEqual((request.steps, request.cfg, request.sampler, request.scheduler), (30, 1, 'euler', 'normal'))
            self.assertTrue(request.vae_tiling)
            self.assertFalse(request.ucache)
            self.assertIsNone(request.speed_mode)
            task = env['save_and_log'].call_args.args[3]
            self.assertEqual(task['renderer'], sd_cpp.Z_IMAGE)
            self.assertEqual(task['text_encoder'], llm.name)
            self.assertEqual(task['split_model_path'], str(self.base))
            for change in (dict(input_image_checkbox=True, current_tab='ip'),):
                with self.assertRaises(sd_cpp.BackendError):
                    env['sd_cpp_handler'](SimpleNamespace(**(vars(job) | change)))
            render.assert_called_once()

    def test_worker_klein_uses_native_references_without_sd_adapters(self):
        from modules import sd_cpp_split
        job, env = self.worker()
        job.renderer = sd_cpp.FLUX_KLEIN
        job.input_image_checkbox, job.current_tab = True, 'ip'
        image = np.zeros((64, 64, 3), np.uint8)
        job.cn_tasks = {'ImagePrompt': [(image, .5, .6)]}
        paths = (self.root / 'flux-2-klein-4b.gguf', self.root / 'Qwen3-4B.gguf', self.root / 'flux2-vae.safetensors')
        with patch.dict(sys.modules, {'modules.guidance': SimpleNamespace(GUIDANCE_STANDARD='Standard')}):
            sd_cpp_split.configure(job, tuple(p.name for p in paths))
        env['prepare_prompt_tasks'].return_value[0][0]['negative'] = ['']
        with patch.object(sd_cpp_split, 'resolve', return_value=paths) as resolve, \
                patch.object(sd_cpp, 'render', return_value=image) as render, patch.object(sd_cpp, 'report_vram'):
            env['sd_cpp_handler'](job)
            resolve.assert_called_once_with(env['modules'].config, job.split_files, sd_cpp.FLUX_KLEIN)
            req = render.call_args.args[1]
            self.assertFalse(req.can_reuse)
            self.assertIn('--ref-image', req.arguments())
            self.assertEqual((req.steps, req.scheduler), (4, 'flux2'))
            task = env['save_and_log'].call_args.args[3]
            self.assertEqual(task['renderer'], sd_cpp.FLUX_KLEIN)
            self.assertIn('FLUX.2 Klein 4B edit', task['image_operation'])

    def test_worker_routes_common_edits_for_each_cpp_model_family(self):
        from modules import sd_cpp_split

        source = np.zeros((64, 64, 3), np.uint8)
        mask = np.full((64, 64), 255, np.uint8)
        loras = self.root / 'unused.safetensors'
        for family in ('SDXL', 'SD 1.5', *sd_cpp.SPLIT_BACKENDS):
            for operation in ('Inpaint', 'Outpaint', 'Variation', 'Upscale', 'Fast Upscale'):
                with self.subTest(family=family, operation=operation):
                    job, env = self.worker()
                    job.input_image_checkbox = True
                    job.current_tab = 'inpaint' if operation in ('Inpaint', 'Outpaint') else 'uov'
                    job.cpp_tiled_vae = True
                    job.overwrite_step = 11
                    direct = operation == 'Fast Upscale'
                    upscale = 'Upscale' in operation
                    is_split = family in sd_cpp.SPLIT_BACKENDS
                    paths = (self.base, self.root / 'encoder.gguf', self.root / 'vae.safetensors')
                    if is_split:
                        job.renderer = family
                        with patch.dict(sys.modules, {'modules.guidance': SimpleNamespace(GUIDANCE_STANDARD='Standard')}):
                            sd_cpp_split.configure(job, tuple(p.name for p in paths))
                        env['prepare_prompt_tasks'].return_value[0][0]['negative'] = ['']
                    if direct:
                        env['prepare_prompt_tasks'].return_value[1].append((loras.name, 1.))
                    job.performance_selection = SimpleNamespace(steps_uov=lambda: 18)
                    output = np.full((128, 128, 3), 9, np.uint8) if upscale else source
                    edit = SimpleNamespace(mode=operation, image=output, strength=.7, direct=direct,
                                           upscale=upscale, tiled=False, fooocus=None, tile_count=1,
                                           area=None, output_shape=output.shape[:2], outpaint_sides=(),
                                           mask=mask if job.current_tab == 'inpaint' else None)
                    edit.request = lambda req: replace(req, init_image=source, mask=edit.mask, strength=edit.strength)
                    edit.finish = Mock(return_value=output)
                    env['prepare_cpp_edit'] = Mock(return_value=edit)
                    with patch.object(sd_cpp_split, 'resolve', return_value=paths), \
                            patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, family == 'SD 1.5')), \
                            patch.object(sd_cpp, 'render', return_value=source) as draw, \
                            patch.object(sd_cpp, 'report_vram'):
                        env['sd_cpp_handler'](job)
                    env['prepare_cpp_edit'].assert_called_once_with(job, use_fooocus_head=family == 'SDXL')
                    if direct:
                        draw.assert_not_called()
                        self.assertEqual(sd_cpp.resolve_loras.call_args.args[0], [])
                    else:
                        req = draw.call_args.args[1]
                        self.assertIs(req.mask, edit.mask)
                        self.assertTrue(req.vae_tiling)
                        self.assertEqual(req.steps, 11)
                        self.assertEqual(req.split_backend, family if is_split else None)
                        self.assertEqual(req.sd1, family == 'SD 1.5')
                        edit.finish.assert_called_once_with(source)
                    saved = env['save_and_log'].call_args
                    self.assertIs(saved.args[2][0], output)
                    self.assertEqual(saved.args[3]['image_operation'], operation)
                    self.assertEqual(saved.args[3]['sampling_steps'], 0 if direct else 11)
                    self.assertEqual(job.refiner_model_name, 'None')

    def test_worker_stops_at_bridge(self):
        job, env = self.worker()

        def stop(*args, **kwargs):
            job.last_stop = 'stop'
            return np.zeros((64, 64, 3), np.uint8)

        with patch.object(sd_cpp, 'local_checkpoint', side_effect=[(self.base, False), (self.sd1, True)]), \
                patch.object(sd_cpp, 'render', side_effect=stop) as draw, patch.object(sd_cpp, 'report_vram'):
            env['sd_cpp_handler'](job)
        draw.assert_called_once()
        env['save_and_log'].assert_not_called()

    def test_worker_refines_exactly_once_and_saves_only_final(self):
        job, env = self.worker()
        bridge = np.full((64, 64, 3), 77, np.uint8)
        final = np.full_like(bridge, 33)
        with patch.object(sd_cpp, 'local_checkpoint', side_effect=[(self.base, False), (self.sd1, True)]), \
                patch.object(sd_cpp, 'render', side_effect=[bridge, final]) as draw, \
                patch.object(sd_cpp, 'report_vram'), patch.object(sd_cpp.session, 'release') as release:
            env['sd_cpp_handler'](job)
        first, second = [call.args[1] for call in draw.call_args_list]
        self.assertEqual((first.steps, second.steps), (12, 18))
        self.assertIs(second.init_image, bridge)
        self.assertEqual(second.checkpoint, self.sd1)
        release.assert_called_once()
        env['save_and_log'].assert_called_once()
        self.assertIs(env['save_and_log'].call_args.args[2][0], final)
        self.assertEqual(env['save_and_log'].call_args.args[3]['cpp_switch'], 12)

    def test_bridge_batches_both_phases_and_keeps_one_context_per_model(self):
        job, env = self.worker()
        job.image_number = 2
        tasks = [dict(positive=['tree'], negative=['fog'], task_seed=42),
                 dict(positive=['tree'], negative=['fog'], task_seed=43)]
        env['prepare_prompt_tasks'].return_value = (tasks, [], True)
        bases = [np.full((64, 64, 3), index + 1, np.uint8) for index in range(2)]
        finals = [np.full((64, 64, 3), 10 + index, np.uint8) for index in range(2)]
        with patch.object(sd_cpp, 'local_checkpoint', side_effect=[(self.base, False), (self.sd1, True)]), \
                patch.object(sd_cpp, 'render', side_effect=bases + finals) as draw, \
                patch.object(sd_cpp, 'report_vram'), patch.object(sd_cpp.session, 'release') as release:
            env['sd_cpp_handler'](job)
        calls = [call.args[1] for call in draw.call_args_list]
        self.assertEqual([call.steps for call in calls], [12, 12, 18, 18])
        self.assertEqual([call.checkpoint for call in calls[:2]], [self.base, self.base])
        self.assertEqual([call.checkpoint for call in calls[2:]], [self.sd1, self.sd1])
        self.assertEqual([call.init_image for call in calls[2:]], bases)
        self.assertEqual(release.call_count, 1)
        self.assertEqual(env['save_and_log'].call_count, 2)

    def test_sd1_base_and_invalid_combinations(self):
        job, env = self.worker()
        job.refiner_model_name = 'None'
        job.style_selections = ['V2']
        env['prepare_prompt_tasks'].return_value[1].append(('sd_xl_offset_example-lora_1.0.safetensors', .1))
        with patch.object(sd_cpp, 'local_checkpoint', return_value=(self.sd1, True)), \
                patch.object(sd_cpp, 'render') as draw, patch.object(sd_cpp, 'report_vram'):
            env['sd_cpp_handler'](job)
            self.assertTrue(draw.call_args.args[1].sd1)
            self.assertFalse(job.cpp_expansion)
            self.assertEqual(sd_cpp.resolve_loras.call_args.args[0], [])
            for change in (dict(refiner_model_name='other'), dict(input_image_checkbox=True, current_tab='ip'),
                           dict(renderer=sd_cpp.COMPARE)):
                with self.assertRaises(sd_cpp.BackendError):
                    env['sd_cpp_handler'](SimpleNamespace(**(vars(job) | change)))
            draw.assert_called_once()
