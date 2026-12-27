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
        self.root = Path(tmp.name).resolve()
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

    def test_real_checkpoint_vae_and_lora_headers_without_torch(self):
        from safetensors.numpy import save_file
        value = np.zeros(1, np.float16)
        save_file({'model.diffusion_model.input_blocks.1.1.attn2.to_k.weight': np.zeros((1, 768), np.float16),
                   'cond_stage_model.transformer.x': value, 'first_stage_model.decoder.x': value,
                   'first_stage_model.encoder.x': value}, self.sd1)
        save_file({'lora_down.weight': value}, self.base)
        with patch.dict(sys.modules, torch=None):
            self.assertEqual(sd_cpp.local_checkpoint(self.sd1.name, [self.root], encoder=True), (self.sd1, True))
            self.assertEqual(sd_cpp.resolve_vae(self.sd1.name, self.root), self.sd1)
            self.assertEqual(sd_cpp.resolve_loras([(self.base.name, .5)], [self.root]), ((self.base, .5),))
            with self.assertRaises(sd_cpp.BackendError):
                sd_cpp.resolve_loras([(self.sd1.name, .5)], [self.root])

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
                              disable_preview=False, last_stop=False, yields=[])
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

    def finish_modules(self):
        # Exercise the actual edit/request code without loading the desktop stack.
        from PIL import Image
        util = SimpleNamespace(HWC3=lambda img: img, get_image_shape_ceil=Mock(), get_shape_ceil=lambda *_: 1024,
                               set_image_shape_ceil=Mock(),
                               resample_image=lambda img, w, h: np.asarray(Image.fromarray(img).resize((w, h))))
        return patch.dict(sys.modules, {'modules.util': util, 'cv2': Mock()})

    def test_box_history_resolves_each_image_independently(self):
        from modules import composition
        import random
        job, env = self.worker()
        job.refiner_model_name = 'None'
        job.image_number = 2
        job.composition = dict(enabled=True, boxes=[dict(x=0, y=0, w=.5, h=1, prompt='[[red,blue]]')])
        job.read_wildcards_in_order = False
        env.update(random=random, apply_wildcards=lambda text, *_: text,
                   apply_arrays=lambda text, i: text[2:-2].split(',')[i], **{
                       name: getattr(composition, name) for name in ('parse_composition', 'serialize_composition',
                                                                  'active_boxes', 'validate_composition_mode')})
        env['prepare_prompt_tasks'].return_value = ([
            dict(positive=['tree'], negative=[''], task_seed=42+i, image_index=i) for i in range(2)
        ], [], True)
        history = []
        env['save_and_log'].side_effect = lambda job, *_args, **_kw: history.append(
            composition.active_boxes(job.composition_metadata)[0]['prompt'])
        with patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)), \
                patch.object(sd_cpp, 'render', return_value=np.zeros((64,64,3), np.uint8)), \
                patch.object(sd_cpp, 'report_vram'):
            env['sd_cpp_handler'](job)
        self.assertEqual(history, ['red', 'blue'])
        self.assertEqual(job.composition['boxes'][0]['prompt'], '[[red,blue]]')

    def test_incompatible_second_pass_stops_before_render(self):
        from modules import flags
        job, env = self.worker()
        job.refiner_model_name = 'None'
        job.overwrite_width = job.overwrite_height = 1536
        job.cpp_finish = (flags.upscale_2, self.base.name, .2, 0, False, None)
        with patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)), \
                patch.object(sd_cpp, 'render') as render, self.assertRaisesRegex(sd_cpp.BackendError, 'Tiled Detail'):
            env['sd_cpp_handler'](job)
        render.assert_not_called()
        env['pipeline'].release_models.assert_not_called()

    def test_enhance_upload_keeps_split_metadata_for_final_save(self):
        import modules
        from modules import sd_cpp_split as split, sd_cpp_finish as finish
        job, env = self.worker()
        job.renderer = sd_cpp.FLUX_KLEIN
        job.refiner_model_name = 'None'
        job.split_files = ('base.gguf', 'my/encoder.gguf', 'vae.safetensors')
        job.input_image_checkbox = job.enhance_checkbox = True
        job.current_tab = 'enhance'
        job.enhance_ctrls, job.enhance_uov_method = [['face']], 'Disabled'
        job.enhance_input_image = np.zeros((64, 64, 3), np.uint8)
        job.cpp_finish = (finish.REFINE, self.base.name, .25, 0, False, None)
        env['args_manager'].args.sam3_url = ''
        env.update(enhance_cpp=Mock(return_value=job.enhance_input_image), HWC3=lambda v: v,
                   persist_last_enhancement=Mock())
        paths = tuple(self.root / entry for entry in job.split_files)
        with self.finish_modules(), patch.object(split, 'resolve', return_value=paths), \
                patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)), \
                patch.object(sd_cpp, 'render', return_value=job.enhance_input_image), \
                patch.object(modules, 'sd_cpp_enhance', SimpleNamespace(stages=lambda *_: ['Enhance']), create=True):
            env['sd_cpp_handler'](job)
        task = env['save_and_log'].call_args.args[3]
        self.assertEqual(task['split_model_path'], str(paths[0]))
        self.assertEqual(task['renderer'], job.renderer)
        self.assertEqual(task['text_encoder'], job.split_files[1])
        self.assertEqual(task['cpp_finish']['finish_model'], self.base.name)

    def test_after_generation_uses_each_rgb_result_and_only_saves_final(self):
        from modules import sd_cpp_finish as finish, sd_cpp_split as split
        for family, (steps, scheduler) in sd_cpp.SPLIT_BACKENDS.items():
            job, env = self.worker()
            job.image_number = 2
            job.refiner_model_name = 'None'
            names = ('second.gguf', 'encoder.gguf', 'vae.safetensors')
            target = split.BASE_PREFIX[family] + names[0]
            job.cpp_finish = (finish.REFINE, target, .25, 0, False, names[1:])
            env['prepare_prompt_tasks'].return_value = ([
                dict(positive=[word], negative=['fog'], task_seed=42+i) for i, word in enumerate(('tree', 'bird'))
            ], [], True)
            pixels = [np.full((64, 64, 3), i, np.uint8) for i in range(4)]
            paths = tuple(self.root / name for name in names)
            with self.subTest(family=family), self.finish_modules(), \
                    patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)), \
                    patch.object(split, 'resolve', return_value=paths) as lookup, \
                    patch.object(sd_cpp, 'render', side_effect=pixels) as render, patch.object(sd_cpp, 'report_vram'):
                env['sd_cpp_handler'](job)
                lookup.assert_called_once_with(env['modules'].config, names, family)
                self.assertEqual(render.call_count, 4)
                self.assertEqual(env['save_and_log'].call_count, 2)
                for i in range(2):
                    req = render.call_args_list[2*i+1].args[1]
                    self.assertIs(req.init_image, pixels[2*i])
                    self.assertEqual((req.checkpoint, req.llm, req.vae), paths)
                    self.assertEqual((req.steps, req.scheduler, req.cfg, req.strength), (steps, scheduler, 1., .25))
                    self.assertEqual((req.prompt, req.negative, req.seed), (('tree', 'bird')[i], '', 42+i))
                    self.assertIn('--init-img', req.arguments())
                    saved = env['save_and_log'].call_args_list[i].args
                    self.assertIs(saved[2][0], pixels[2*i+1])
                    self.assertEqual(saved[3]['cpp_finish']['finish_model'], target)

    def test_batch_refine_groups_models_and_keeps_each_seed_and_source(self):
        from modules import sd_cpp_finish as finish
        for skipped in (None, 1, 4):
            job, env = self.worker()
            job.image_number, job.refiner_model_name = 3, 'None'
            job.cpp_finish = (finish.REFINE, self.sd1.name, .25, 8, False, None)
            tasks = [dict(positive=[str(i)], negative=['fog'], task_seed=40+i) for i in range(3)]
            env['prepare_prompt_tasks'].return_value = (tasks, [], True)
            calls = []
            def draw(cli, req, cancelled, progress, **kwargs):
                number = len(calls)
                calls.append((req.checkpoint, req.seed))
                self.assertTrue(req.can_reuse)
                self.assertEqual(req.prompt, str(req.seed - 40))
                if number == skipped:
                    job.last_stop = 'skip'
                    raise sd_cpp.Cancelled()
                progress(req.steps)
                if req.checkpoint == self.base:
                    return np.full((64, 64, 3), req.seed, np.uint8)
                self.assertTrue(np.all(req.init_image == req.seed))
                return req.init_image + 1

            with self.subTest(skip=skipped), self.finish_modules(), \
                    patch.object(sd_cpp, 'local_checkpoint', side_effect=[(self.sd1, True), (self.base, False)]), \
                    patch.object(sd_cpp, 'library_for', return_value=self.dll), \
                    patch.object(sd_cpp.session, 'release') as release, \
                    patch.object(sd_cpp, 'render', side_effect=draw), patch.object(sd_cpp, 'report_vram'):
                env['sd_cpp_handler'](job)
                release.assert_called_once()
                self.assertEqual(calls[:3], [(self.base, seed) for seed in range(40, 43)])
                self.assertEqual(calls[3:], [(self.sd1, seed) for seed in range(40, 43)
                                              if skipped != 1 or seed != 41])
                saved = env['save_and_log'].call_args_list
                self.assertEqual([c.args[2][0][0, 0, 0] for c in saved],
                                 [41, 42, 43] if skipped is None else [41, 43])
                percentages = [c.args[1] for c in env['progressbar'].call_args_list]
                self.assertEqual(percentages, sorted(percentages))
                self.assertFalse(job.last_stop)

    def test_cpp_dispatch_keeps_only_cpu_prepared_inputs_warm(self):
        path = Path(sd_cpp.__file__).with_name('async_worker.py')
        dispatch = next(n for n in ast.walk(ast.parse(path.read_bytes()))
                        if isinstance(n, ast.FunctionDef) and n.name == 'run_generation')
        dispatch.decorator_list = []
        job, env = self.worker()
        env.update(handler=Mock(), sd_cpp_handler=Mock())
        env['flags'].sampler_list = ['euler']
        exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(path), 'exec'), env)
        job.input_image_checkbox = True
        with patch.object(sd_cpp.session, 'release') as release:
            for renderer, tab, method, companion, warm in (
                    (sd_cpp.SD_CPP, 'uov', 'Vary (Strong)', False, True),
                    (sd_cpp.SD_CPP, 'uov', 'Upscale (2x)', False, False),
                    (sd_cpp.SD_CPP, 'inpaint', '', True, False),
                    (sd_cpp.SD_CPP, 'inpaint', '', False, True),
                    (sd_cpp.FLUX_KLEIN, 'ip', '', True, True),
                    (sd_cpp.FLUX3_KLEIN, 'ip', '', False, True),
                    (sd_cpp.Z_IMAGE, 'inpaint', '', True, True),
                    (sd_cpp.Z_IMAGE, 'ip', '', False, False)):
                job.renderer, job.current_tab, job.uov_method = renderer, tab, method
                env['args_manager'].args.sd_cpp_inpaint = companion
                for safety in (True, False):
                    release.reset_mock()
                    job.black_out_nsfw = safety
                    env['run_generation'](job)
                    self.assertEqual(release.called, safety or not warm)

    def test_after_generation_flux_to_sd_upscale_uses_clean_recipe(self):
        from modules import flags, sd_cpp_finish as finish, sd_cpp_split as split
        job, env = self.worker()
        job.renderer = sd_cpp.FLUX_KLEIN
        job.overwrite_upscale_strength = .85
        env['modules'].config.path_upscale_models = self.root
        paths = (self.root / 'base.gguf', self.root / 'encoder.gguf', self.root / 'vae.safetensors')
        with patch.dict(sys.modules, {'modules.guidance': SimpleNamespace(GUIDANCE_STANDARD='Standard')}):
            split.configure(job, tuple(p.name for p in paths))
        env['prepare_prompt_tasks'].return_value[0][0]['negative'] = ['']
        source = np.full((128, 128, 3), 91, np.uint8)
        for sd1, method, size in ((False, flags.upscale_15, 192), (True, flags.upscale_2, 256)):
            job.cpp_finish = (method, self.sd1.name, .2, 9, True, None)
            env['save_and_log'].reset_mock()
            with self.subTest(method=method), self.finish_modules(), \
                    patch.object(sd_cpp, 'local_checkpoint', return_value=(self.sd1, sd1)) as lookup, \
                    patch.object(split, 'resolve', return_value=paths), patch.object(sd_cpp, 'report_vram'), \
                    patch.object(sd_cpp, 'render', side_effect=[source, np.zeros((size, size, 3), np.uint8)]) as render:
                env['sd_cpp_handler'](job)
                lookup.assert_called_once_with(self.sd1.name, [self.root], encoder=True)
                req = render.call_args.args[1]
                self.assertTrue(np.all(req.init_image == 91))
                self.assertEqual(req.init_image.shape, (size, size, 3))
                self.assertEqual((req.sd1, req.steps, req.cfg, req.strength), (sd1, 9, 4., .2))
                self.assertFalse(req.llm or req.vae or req.references or req.loras or req.split_backend)
                self.assertIn('--vae-tiling', req.arguments())
                self.assertEqual(env['save_and_log'].call_count, 2)
                saved = env['save_and_log'].call_args.args
                self.assertEqual((saved[1], saved[5]), (size, size))

    def test_after_generation_failure_keeps_source_but_skip_does_not(self):
        from modules import sd_cpp_finish as finish
        for error in (sd_cpp.BackendError('failed'), sd_cpp.Cancelled()):
            job, env = self.worker()
            job.refiner_model_name = 'None'
            job.cpp_finish = (finish.REFINE, self.base.name, .2, 0, False, None)
            source = np.zeros((64, 64, 3), np.uint8)
            with self.subTest(error=error), self.finish_modules(), \
                    patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)), \
                    patch.object(sd_cpp, 'render', side_effect=[source, error]), patch.object(sd_cpp, 'report_vram'):
                if isinstance(error, sd_cpp.Cancelled):
                    env['sd_cpp_handler'](job)
                    env['yield_result'].assert_not_called()
                else:
                    with self.assertRaisesRegex(sd_cpp.BackendError, 'gallery'):
                        env['sd_cpp_handler'](job)
                    self.assertIs(env['yield_result'].call_args.args[1], source)
                env['save_and_log'].assert_not_called()

    def test_companion_measurements_identify_the_executable_even_in_mixed_jobs(self):
        import hashlib
        from modules import performance_metrics as metrics
        job, env = self.worker()
        env['performance_metrics'] = metrics
        companion = self.root / 'vulkan-1265' / 'fooocus-cli.exe'
        companion.parent.mkdir()
        companion.write_bytes(b'companion')
        env['args_manager'].args.sd_cpp_inpaint = companion
        digest = hashlib.sha256(companion.read_bytes()).hexdigest()
        label = 'vulkan-vulkan-1307'
        companion_label = 'fooocus-inpaint-' + digest[:12]
        edit = replace(self.req, fooocus=SimpleNamespace(mode='detail'))

        def render(cli, req, *args, on_start, **kwargs):
            on_start(SimpleNamespace(args=[str(cli), '--private-argument']))
            return np.zeros((64, 64, 3), np.uint8)

        for requests, expected in (((self.req,), label), ((edit, edit), 'vulkan-' + companion_label),
                                   ((self.req, edit), label + '+' + companion_label),
                                   ((edit, self.req), label + '+' + companion_label)):
            generation = object.__new__(metrics.GenerationMetrics)
            generation.memory = None
            record = generation.record = dict(label=label, counters={}, configuration={})
            with (patch.object(metrics, 'current_metrics', return_value=generation),
                  patch.object(sd_cpp, 'render', side_effect=render), patch('builtins.print') as output):
                for req in requests:
                    env['render_cpp_pass'](job, self.cli, req, None, 0, 100, 'test')
            self.assertEqual(record['label'], expected)
            if edit in requests:
                self.assertEqual(record['configuration']['cpp_inpaint_companion_folder'], 'vulkan-1265')
                self.assertEqual(record['configuration']['cpp_inpaint_companion_sha256'], digest)
                self.assertEqual(record['configuration']['cpp_launcher_label'], label)
                self.assertEqual(record['counters']['cpp_inpaint_companion_calls'], requests.count(edit))
                self.assertIn(digest, str(output.call_args_list))
                self.assertNotIn(str(self.root), str(output.call_args_list))
                self.assertNotIn('--private-argument', str(record))
            else:
                self.assertNotIn('cpp_inpaint_companion_sha256', record['configuration'])

    def test_seedvr_after_generation_receives_the_source_without_second_checkpoint(self):
        import modules
        from modules import flags, sd_cpp_downloads, sd_cpp_workflows
        job, env = self.worker()
        job.refiner_model_name = 'None'
        job.cpp_finish = (flags.upscale_seedvr, None, .25, 0, False, None)
        config = env['modules'].config
        config.path_upscale_models = self.root
        source = np.full((64, 64, 3), 91, np.uint8)
        result = np.full((128, 128, 3), 121, np.uint8)
        weights = (self.root / 'model', self.root / 'vae')
        with self.finish_modules(), patch.object(modules, 'config', config, create=True), \
                patch.object(sd_cpp_downloads, 'seedvr_location', side_effect=lambda cfg, i: (None, weights[i])), \
                patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)) as lookup, \
                patch.object(sd_cpp_workflows, 'restore', return_value=result) as restore, \
                patch.object(sd_cpp, 'render', return_value=source) as render, patch.object(sd_cpp, 'report_vram'):
            env['sd_cpp_handler'](job)
            lookup.assert_called_once()
            render.assert_called_once()
            restore.assert_called_once()
            self.assertIs(restore.call_args.args[1], source)
            self.assertEqual(restore.call_args.args[2:4], (weights, 42))
            env['save_and_log'].assert_called_once()
            self.assertIs(env['save_and_log'].call_args.args[2][0], result)

    def test_native_hires_single_render_and_metadata(self):
        from modules import sd_cpp_finish as finish
        job, env = self.worker()
        method = next(iter(finish.HIGH_RES))
        job.cpp_finish = (method, 'stale.safetensors', .25, 0, True, None)
        job.aspect_ratios_selection = '1152 896'
        job.refiner_model_name = 'None'
        job.cpp_ucache = True

        def draw(cli, request, cancelled, progress, **kwargs):
            self.assertEqual((request.width, request.height, request.steps), (1152, 896, 30))
            self.assertEqual(request.output_size, (1728, 1344))
            self.assertEqual(request.sampling_steps, 38)
            self.assertTrue(request.can_reuse)
            self.assertFalse(request.ucache or request.speed_mode)
            progress(31)
            return np.zeros((1344, 1728, 3), np.uint8)

        with patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)) as load, \
                patch.object(sd_cpp, 'render', side_effect=draw) as render, patch.object(sd_cpp, 'report_vram'):
            env['sd_cpp_handler'](job)
        load.assert_called_once()
        render.assert_called_once()
        self.assertIn('High-Res step 1/8', env['progressbar'].call_args.args[2])
        env['save_and_log'].assert_called_once()
        saved = env['save_and_log'].call_args.args
        self.assertEqual((saved[5], saved[1]), (1728, 1344))
        settings = saved[3]['cpp_finish']
        self.assertEqual(settings, dict(finish_method=method, finish_strength=.25, finish_steps=8,
                                        finish_keep=False, source_resolution='(1152, 896)'))

    def test_restore_hires_settings_without_a_second_model(self):
        from modules import flags, sd_cpp_finish as finish
        path = Path(sd_cpp.__file__).with_name('meta_parser.py')
        function = next(node for node in ast.parse(path.read_bytes()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'cpp_settings')
        config = SimpleNamespace(default_max_lora_number=0, model_filenames=[])
        env = dict(modules=SimpleNamespace(config=config, flags=flags), gr=Mock(),
                   MAX_SAMPLING_STEPS=flags.MAX_SAMPLING_STEPS)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), env)
        for method in finish.HIGH_RES:
            data = dict(renderer=sd_cpp.SD_CPP, finish_method=method, finish_steps='7',
                        finish_strength='0.25', finish_keep=True, source_resolution='(1152, 896)')
            values, enabled = env['cpp_settings'](data)
            self.assertTrue(enabled)
            self.assertEqual(values[-8:-3], [method, None, .25, 7, False])
            for bad in (dict(finish_steps='3.7'), dict(finish_strength='nan'), dict(renderer=sd_cpp.COMPARE)):
                self.assertFalse(env['cpp_settings']({**data, **bad})[1])

    def test_hires_guards_and_recipes(self):
        from modules import sd_cpp_finish as finish
        job, env = self.worker()
        method = next(iter(finish.HIGH_RES))
        job.cpp_finish = (method, None, .25, 8, False, None)
        with self.assertRaisesRegex(sd_cpp.BackendError, 'Refiner'):
            env['sd_cpp_handler'](job)
        req = replace(self.req, hires=finish.HighRes(method))
        for change in (dict(width=3072), dict(width=2048, height=2048), dict(scheduler='ddim_uniform'),
                       dict(hires=finish.HighRes(method, 0)), dict(hires=finish.HighRes(method, .2, 61)),
                       dict(init_image=np.zeros((64, 64, 3), np.uint8)), dict(xl_refiner=self.sd1)):
            with self.assertRaises(sd_cpp.BackendError):
                replace(req, **change).arguments()
        for family, (steps, scheduler) in sd_cpp.SPLIT_BACKENDS.items():
            current = replace(req, split_backend=family, sampler='euler', scheduler=scheduler, cfg=1.,
                              steps=steps, negative='', llm=self.base, vae=self.base, loras=((self.sd1, .6),))
            self.assertIn('--hires', current.arguments())
            self.assertEqual(replace(current, width=1344, height=768).output_size, (2016, 1152))
            image = prepare(self.dll, current, False, True)[1]['image']
            self.assertEqual(image['sample.steps'], steps)
            self.assertEqual(image['hires.steps'], 8)
            self.assertEqual(image['loras'], [(str(self.sd1.resolve()), .6)])
        self.assertIn('--hires', replace(req, sd1=True).arguments())
        self.assertEqual(replace(req, width=1344, height=768).output_size, (2048, 1152))

    def test_missing_finish_weights_prevent_first_render(self):
        from modules import flags, sd_cpp_finish as finish, sd_cpp_downloads
        job, env = self.worker()
        env['modules'].config.path_upscale_models = self.root
        with patch.object(sd_cpp_downloads, 'seedvr_location', return_value=(None, None)), \
                patch.object(sd_cpp, 'render') as render:
            for method in (finish.REFINE, flags.upscale_fast, flags.upscale_seedvr):
                job.cpp_finish = (method, None, .25, 0, False, None)
                with self.subTest(method=method), self.assertRaises(sd_cpp.BackendError):
                    env['sd_cpp_handler'](job)
            render.assert_not_called()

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
            self.assertTrue(req.can_reuse)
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
                        self.assertTrue(req.can_reuse)
                        self.assertEqual(req.sd1, family == 'SD 1.5')
                        edit.finish.assert_called_once_with(source)
                    saved = env['save_and_log'].call_args
                    self.assertIs(saved.args[2][0], output)
                    self.assertEqual(saved.args[3]['image_operation'], operation)
                    self.assertEqual(saved.args[3]['sampling_steps'], 0 if direct else 11)
                    self.assertEqual(job.refiner_model_name, 'None')

    def test_warm_text_job_only_releases_torch_when_needed(self):
        for loaded in ([], [object()]):
            job, env = self.worker()
            job.refiner_model_name = 'None'
            env['ldm_patched'].modules.model_management.current_loaded_models = loaded
            with patch.object(sd_cpp.session, 'process', Mock()), \
                    patch.object(sd_cpp, 'local_checkpoint', return_value=(self.base, False)), \
                    patch.object(sd_cpp, 'render', return_value=np.zeros((64, 64, 3), np.uint8)):
                env['sd_cpp_handler'](job)
            self.assertEqual(env['pipeline'].release_models.called, bool(loaded))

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
