"""SDXL speed experiments must be explicit, bounded and consistent across runtimes."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from modules.sd_cpp import BackendError, RenderRequest
from modules.sd_cpp_helper import measure_schedule
from modules.sd_cpp_session import prepare
from tools.sd_cpp.package_windows import launchers


class TestSpeed(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_SPEED='cfg60',
                         FOOOCUS_CPP_CONV_OFF='0', FOOOCUS_CPP_BATCH_CFG='0')
        env.start()
        self.addCleanup(env.stop)
        self.file = Path(__file__)
        self.req = RenderRequest(self.file, 'positive', 'negative', 1152, 896, 42, 30, 4,
                                 'dpmpp_2m_sde_gpu', 'karras', 2, reuse=True)

    def test_sampling_step_limit(self):
        args = replace(self.req, steps=60).arguments()
        self.assertEqual(args[args.index('--steps') + 1], '60')
        with self.assertRaises(BackendError):
            replace(self.req, steps=61).arguments()

    def test_schedule_matches_cli_and_keeps_noise_seed_steps_and_preview(self):
        expected = 'brownian_tree_rng=cuda,guidance_schedule=4x18+1x12'
        args = self.req.arguments()
        self.assertEqual(args.count('--extra-sample-args'), 1)
        self.assertEqual(args[args.index('--extra-sample-args') + 1], expected)
        key, job = prepare(self.file, self.req, True, True)
        self.assertEqual(job['image']['sample.args'], expected)
        self.assertEqual(job['image']['sample.steps'], 30)
        self.assertEqual(job['image']['seed'], 42)
        self.assertTrue(job['preview'])
        self.assertNotIn('attn_type', job['context'])
        changed = replace(self.req, steps=31, cfg=4.75, sampler='euler')
        self.assertEqual(changed.sample_args(), 'guidance_schedule=4.75x19+1x12')
        self.assertEqual(prepare(self.file, changed, True, True)[0], key)

    def test_default_and_other_backends_unchanged(self):
        for env in ({'FOOOCUS_CPP_SPEED': ''}, {'FOOOCUS_CPP_DEVICE': 'vulkan'},
                    {'FOOOCUS_CPP_DEVICE': 'cpu'}, {'FOOOCUS_CPP_SPEED': 'other'},
                    {'FOOOCUS_CPP_CONV_OFF': '1'}):
            with patch.dict(os.environ, env):
                self.assertIsNone(self.req.speed_mode)
                self.assertEqual(self.req.sample_args(), 'brownian_tree_rng=cuda')
        with patch.dict(os.environ, FOOOCUS_CPP_BATCH_CFG='1'):
            self.assertTrue(self.req.batch_cfg)
            self.assertIsNone(self.req.speed_mode)
            self.assertEqual(self.req.sample_args(), '')

    def test_exclusions(self):
        for opt in (dict(steps=19), dict(cfg=1.), dict(sampler='euler_cfg_pp'),
                    dict(sampler='euler_a_cfg_pp'), dict(sampler='lcm'), dict(sampler='tcd')):
            self.assertIsNone(replace(self.req, **opt).cfg_cutoff)
        for mode in ('cfg60', 'sage', 'int8', 'spectrum', 'int8-spectrum', 'sage-spectrum'):
            with patch.dict(os.environ, FOOOCUS_CPP_SPEED=mode):
                for opts in (dict(trace_cfg=True), dict(reuse=False), dict(ucache=True), dict(vae_tiling=True),
                             dict(init_image=object()), dict(image_prompts=object())):
                    self.assertIsNone(replace(self.req, **opts).speed_mode)

    def test_sage_is_a_separate_model_context(self):
        key, _ = prepare(self.file, self.req, True, True)
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='sage'):
            new, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(key, new)
            self.assertEqual(job['context']['attn_type'], 'diffusion=sage')
            args = self.req.arguments()
            self.assertEqual(args[args.index('--attn-type') + 1], 'diffusion=sage')
            self.assertEqual(job['image']['sample.args'], 'brownian_tree_rng=cuda')

    def test_int8_and_spectrum_cli_and_library(self):
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='int8'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertEqual(job['context']['attn_type'], 'diffusion=int8')
            self.assertIn('diffusion=int8', self.req.arguments())
            self.assertNotIn('cache.mode', job['image'])
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='spectrum'):
            other, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(key, other)
            self.assertEqual(job['image']['cache.mode'], 'spectrum')
            self.assertNotIn('attn_type', job['context'])
            self.assertIn('spectrum', self.req.arguments())
            self.assertIn('warmup=10,window=2,flex=0.0,stop=0.666667', self.req.arguments())
            image = job['image']
            self.assertEqual([image['cache.spectrum_' + k] for k in
                              ('warmup_steps', 'window_size', 'flex_window', 'stop_percent')],
                             [10, 2, 0., .666667])
            for n in range(12, 201):
                opts = replace(self.req, steps=n).spectrum_options()
                self.assertGreaterEqual(opts['warmup'], n / 3)
                self.assertLessEqual(int(opts['stop'] * n), 2 * n / 3)
            for sampler in ('euler_cfg_pp', 'euler_a_cfg_pp', 'lcm', 'tcd'):
                self.assertIsNone(replace(self.req, sampler=sampler).speed_mode)
            self.assertIsNone(replace(self.req, steps=8).speed_mode)

    def test_combined_mode_keeps_spectrum_light_schedule_and_int8_context(self):
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='spectrum'):
            light_key, light = prepare(self.file, self.req, True, True)
            args = self.req.arguments()
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='int8'):
            int8_key, int8 = prepare(self.file, self.req, True, True)
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='int8-spectrum'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertEqual(key, int8_key)
            self.assertNotEqual(key, light_key)
            self.assertEqual(job['context'], int8['context'])
            self.assertEqual(job['image'], light['image'])
            combined = self.req.arguments()
            pos = combined.index('--attn-type')
            self.assertEqual(combined[pos:pos + 2], ['--attn-type', 'diffusion=int8'])
            self.assertEqual(combined[:pos] + combined[pos + 2:], args)
            for req in (replace(self.req, steps=8), replace(self.req, sampler='euler_cfg_pp')):
                self.assertIsNone(req.diffusion_attention)
                self.assertFalse(req.spectrum_enabled)
                self.assertNotIn('--attn-type', req.arguments())
                self.assertNotIn('--cache-mode', req.arguments())

    def test_actual_spectrum_label_and_controlled_ladder(self):
        for profile in ('medium', 'bold'):
            with patch.dict(os.environ, FOOOCUS_CPP_SPEED='sage-spectrum', FOOOCUS_CPP_SPECTRUM=profile):
                self.assertEqual(self.req.speed_label, 'SageAttention + Spectrum ' + profile.title())
                detail = replace(self.req, test_speed='sage-spectrum')
                self.assertEqual(detail.speed_label, 'SageAttention + Spectrum Light')
                self.assertAlmostEqual(detail.spectrum_options()['stop'], .666667)

    def test_every_speed_mode_has_a_label(self):
        # async_worker keys task['cpp_speed'] by speed_mode and crashed once
        # on a missing entry; cfg60 reports through cfg_cutoff and needs none.
        from modules.sd_cpp import SPEED_LABELS
        for mode in ('int8', 'sage', 'spectrum', 'int8-spectrum', 'sage-spectrum'):
            with patch.dict(os.environ, FOOOCUS_CPP_SPEED=mode):
                self.assertEqual(self.req.speed_mode, mode)
                self.assertIn(mode, SPEED_LABELS)

    def test_sage_spectrum_combines_sage_context_with_spectrum_schedule(self):
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='spectrum'):
            light_key, light = prepare(self.file, self.req, True, True)
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='sage'):
            sage_key, sage = prepare(self.file, self.req, True, True)
        with patch.dict(os.environ, FOOOCUS_CPP_SPEED='sage-spectrum'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertEqual(key, sage_key)
            self.assertNotEqual(key, light_key)
            self.assertEqual(job['context'], sage['context'])
            self.assertEqual(job['context']['attn_type'], 'diffusion=sage')
            self.assertEqual(job['image'], light['image'])
            combined = self.req.arguments()
            self.assertEqual(combined[combined.index('--attn-type') + 1], 'diffusion=sage')
            self.assertIn('--cache-mode', combined)
            for req in (replace(self.req, steps=8), replace(self.req, sampler='euler_cfg_pp')):
                self.assertIsNone(req.diffusion_attention)
                self.assertFalse(req.spectrum_enabled)
                self.assertNotIn('--attn-type', req.arguments())
                self.assertNotIn('--cache-mode', req.arguments())

    def test_confirm_actual_program_and_exclude_warmup(self):
        _, job = prepare(self.file, self.req, True, True)
        source = b'prompt = "secret"\n    guided = cfg(pos, neg, scale = cfg_scale, schedule = %s)\n'
        stats = {}
        measure_schedule(stats, job['image'], [9.] + [1.] * 17 + [.5] * 12,
                         source % json.dumps([4.] * 18 + [1.] * 12).encode())
        self.assertEqual(stats, dict(schedule_confirmed=True, guided_mean=1., positive_mean=.5))
        for program in (None, b'prompt = "secret"', source % b'[4, 1]',
                        source % json.dumps([4.] * 30).encode()):
            stats = {}
            measure_schedule(stats, job['image'], [], program)
            self.assertFalse(stats.get('schedule_confirmed'))
            self.assertNotIn('guided_mean', stats)
            self.assertNotIn('secret', repr(stats))

    def test_conv_direct_override_is_isolated_and_keeps_speed_modes(self):
        base, job = prepare(self.file, self.req, True, True)
        self.assertNotIn('conv_direct_mode', job['context'])
        with patch.dict(os.environ, FOOOCUS_CPP_CONV_DIRECT='off'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(base, key)
            self.assertEqual(job['context']['conv_direct_mode'], 'auto,diffusion=off')
            args = self.req.arguments()
            pos = args.index('--conv-direct')
            self.assertEqual(args[pos:pos + 2], ['--conv-direct', 'auto,diffusion=off'])
            # The override must not disable the speed experiments or batching.
            for mode in ('spectrum', 'int8-spectrum', 'sage-spectrum'):
                with patch.dict(os.environ, FOOOCUS_CPP_SPEED=mode):
                    self.assertIsNotNone(self.req.speed_mode)
                    self.assertIn('--conv-direct', self.req.arguments())
            with patch.dict(os.environ, FOOOCUS_CPP_BATCH_CFG='1', FOOOCUS_CPP_SPEED=''):
                self.assertTrue(self.req.batch_cfg)
                self.assertIn('--conv-direct', self.req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_CONV_DIRECT='invalid'):
            self.assertIsNone(self.req.conv_direct)
            self.assertNotIn('--conv-direct', self.req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_CONV_DIRECT='vae-off'):
            vae_key, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(base, vae_key)
            self.assertEqual(job['context']['conv_direct_mode'], 'auto,vae=off')
            args = self.req.arguments()
            self.assertEqual(args[args.index('--conv-direct') + 1], 'auto,vae=off')

    def test_spectrum_profiles_are_opt_in_and_light_stays_default(self):
        self.assertEqual(self.req.spectrum_options(), dict(warmup=10, window=2, flex=0., stop=.666667))
        with patch.dict(os.environ, FOOOCUS_CPP_SPECTRUM='medium'):
            self.assertEqual(self.req.spectrum_options(), dict(warmup=8, window=2, flex=0., stop=.75))
            with patch.dict(os.environ, FOOOCUS_CPP_SPEED='int8-spectrum'):
                key, job = prepare(self.file, self.req, True, True)
                image = job['image']
                self.assertEqual([image['cache.spectrum_' + k] for k in
                                  ('warmup_steps', 'window_size', 'flex_window', 'stop_percent')],
                                 [8, 2, 0., .75])
                self.assertIn('warmup=8,window=2,flex=0.0,stop=0.75', self.req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_SPECTRUM='bold'):
            self.assertEqual(self.req.spectrum_options(), dict(warmup=8, window=2, flex=0., stop=.85))
            for steps, warmup in ((12, 3), (31, 8)):
                self.assertEqual(replace(self.req, steps=steps).spectrum_options(),
                                 dict(warmup=warmup, window=2, flex=0., stop=.85))
        with patch.dict(os.environ, FOOOCUS_CPP_SPECTRUM='turbo'):
            self.assertEqual(self.req.spectrum_options(), dict(warmup=10, window=2, flex=0., stop=.666667))

    def test_linear_i8_is_orthogonal_and_gets_its_own_context(self):
        base, job = prepare(self.file, self.req, True, True)
        self.assertNotIn('linear_type', job['context'])
        with patch.dict(os.environ, FOOOCUS_CPP_LINEAR='i8'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(base, key)
            self.assertEqual(job['context']['linear_type'], 'diffusion=i8')
            args = self.req.arguments()
            self.assertEqual(args[args.index('--linear-type') + 1], 'diffusion=i8')
            # INT8 linear composes with the speed modes instead of replacing them.
            for mode in ('int8', 'spectrum', 'int8-spectrum', 'sage', 'sage-spectrum'):
                with patch.dict(os.environ, FOOOCUS_CPP_SPEED=mode):
                    self.assertIsNotNone(self.req.speed_mode)
                    self.assertIn('--linear-type', self.req.arguments())
            with patch.dict(os.environ, FOOOCUS_CPP_CONV_DIRECT='off'):
                self.assertIn('--linear-type', self.req.arguments())
                self.assertIn('--conv-direct', self.req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_LINEAR='nope'):
            self.assertIsNone(self.req.linear_i8)
            self.assertNotIn('--linear-type', self.req.arguments())

    def test_unet_quant_is_opt_in_unet_only_and_gets_its_own_context(self):
        base, job = prepare(self.file, self.req, True, True)
        self.assertNotIn('tensor_type_rules', job['context'])
        with patch.dict(os.environ, FOOOCUS_CPP_QUANT='q8_0'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(base, key)
            self.assertEqual(job['context']['tensor_type_rules'], '^model\\.diffusion_model\\.=q8_0')
            args = self.req.arguments()
            pos = args.index('--tensor-type-rules')
            self.assertEqual(args[pos:pos + 2], ['--tensor-type-rules', '^model\\.diffusion_model\\.=q8_0'])
            # Quantized UNet weights compose with every other experiment.
            for env in (dict(FOOOCUS_CPP_LINEAR='i8'), dict(FOOOCUS_CPP_SPEED='int8-spectrum'),
                        dict(FOOOCUS_CPP_CONV_DIRECT='off')):
                with patch.dict(os.environ, env):
                    self.assertIn('--tensor-type-rules', self.req.arguments())
        for raw in ('', 'q7_0', 'fp8'):
            with patch.dict(os.environ, FOOOCUS_CPP_QUANT=raw):
                self.assertIsNone(self.req.unet_quant)
                self.assertNotIn('--tensor-type-rules', self.req.arguments())

    def test_unbatch_cfg_is_opt_in_and_changes_the_context_key(self):
        base, job = prepare(self.file, self.req, True, True)
        self.assertNotIn('batched_cfg', job['context'])
        with patch.dict(os.environ, FOOOCUS_CPP_UNBATCH='1'):
            key, job = prepare(self.file, self.req, True, True)
            self.assertNotEqual(base, key)
            self.assertIs(job['context']['batched_cfg'], False)
            args = self.req.arguments()
            pos = args.index('--batched-cfg')
            self.assertEqual(args[pos:pos + 2], ['--batched-cfg', 'off'])
            # Unbatching composes with every experiment.
            for env in (dict(FOOOCUS_CPP_SPEED='spectrum'), dict(FOOOCUS_CPP_SPEED='sage-spectrum'),
                        dict(FOOOCUS_CPP_LINEAR='i8'),
                        dict(FOOOCUS_CPP_QUANT='q8_0'), dict(FOOOCUS_CPP_CONV_DIRECT='off')):
                with patch.dict(os.environ, env):
                    self.assertIn('--batched-cfg', self.req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_UNBATCH='0'):
            self.assertFalse(self.req.unbatch_cfg)
            self.assertNotIn('--batched-cfg', self.req.arguments())

    def test_speed_default_lives_in_start_cpp_and_legacy_opts_out(self):
        files = launchers()
        standard = files['Start-CPP.bat']
        self.assertIn(b'if not defined FOOOCUS_CPP_SPEED set "FOOOCUS_CPP_SPEED=sage-spectrum"', standard)
        self.assertIn(b'Start-CPP-Legacy.bat', standard)
        legacy = files['Start-CPP-Legacy.bat']
        self.assertIn(b'setlocal', legacy)
        self.assertIn(b'FOOOCUS_CPP_SPEED=none', legacy)
        self.assertIn(b'call "%~dp0Start-CPP.bat"', legacy)
        self.assertNotIn(b'\n', legacy.replace(b'\r\n', b''))
