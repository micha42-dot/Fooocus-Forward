"""Exercise the actual helper protocol without a GPU or a full checkpoint."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from modules import sd_cpp, sd_cpp_session as runtime
from modules.sd_cpp_helper import Engine


HELPER = r"""
import json, sys, time

def send(kind, info, w=0, h=0, pixel=0):
    out = sys.stdout.buffer
    out.write(json.dumps([kind, info, w, h]).encode() + b'\n')
    out.write(bytes([pixel]) * (w * h * 3))
    out.flush()

send('ready', ['CPU'])
for line in sys.stdin.buffer:
    job = json.loads(line)
    image = job['image']
    if 'strength' in image:
        data = sys.stdin.buffer.read(image['width'] * image['height'] * 3)
        if data != bytes([image['seed'], 10, 0]) * (image['width'] * image['height']):
            sys.exit(2)
    if job.get('masked'):
        data = sys.stdin.buffer.read(image['width'] * image['height'])
        if data != bytes([255, 0]) * (image['width'] * image['height'] // 2):
            sys.exit(3)
    if image['prompt'] == 'load error':
        send('error', 'model loading: CPP status 1')
        sys.exit(0)
    if image['prompt'] == 'crash':
        sys.exit(1)
    if job['preview']:
        send('step', 1, 8, 10, 10)
    else:
        send('step', 1)
    if image['prompt'] == 'stall':
        time.sleep(20)
    send('image', {'sample': .75}, image['width'], image['height'], image['seed'] % 256)
"""


class TestSession(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='cpp session ')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        helper = root / 'helper.py'
        helper.write_text(HELPER)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(runtime, 'HELPER', helper))
        stack.enter_context(patch.dict(os.environ, FOOOCUS_CPP_REUSE='1', FOOOCUS_CPP_CONV_OFF='0',
                                     FOOOCUS_CPP_BATCH_CFG='0'))
        self.cli = root / 'sd-cli.exe'
        self.cli.touch()
        self.library = root / {'win32': 'stable-diffusion.dll', 'darwin': 'libstable-diffusion.dylib'}.get(
            sys.platform, 'libstable-diffusion.so')
        self.library.touch()
        model = root / 'base.safetensors'
        model.touch()
        self.req = sd_cpp.RenderRequest(model, 'private prompt', 'fog', 64, 80, 42, 16, 5,
                                        'dpmpp_2m_sde_gpu', 'karras', 2, reuse=True)
        self.session = runtime.Session()
        stack.enter_context(patch.object(sd_cpp, 'session', self.session))
        self.addCleanup(self.session.release)

    def draw(self, request=None, **options):
        return sd_cpp.render(self.cli, request or self.req, options.pop('cancelled', lambda: False),
                             options.pop('progress', Mock()), **options)

    def test_z_image_reuses_context_until_encoder_or_family_changes(self):
        root = self.cli.parent
        encoder = root / 'qwen.gguf'
        vae = root / 'ae.safetensors'
        encoder.touch()
        vae.touch()
        req = replace(self.req, split_backend=sd_cpp.Z_IMAGE, llm=encoder, vae=vae, steps=8, cfg=1., sampler='euler',
                      negative='', scheduler='normal', clip_skip=1)
        preview = Mock()
        self.draw(req, preview=preview)
        preview.assert_called_once()
        first = self.session.process
        self.assertIsNotNone(first)
        self.draw(replace(req, seed=123))
        self.assertIs(self.session.process, first)
        encoder.write_bytes(b'changed')
        self.draw(req)
        second = self.session.process
        self.assertIsNot(second, first)
        self.draw(self.req)
        self.assertIsNot(self.session.process, second)

    def test_reuse_includes_fresh_prompts_seeds_and_previews(self):
        frame, stage, progress = Mock(), Mock(), Mock()
        result = self.draw(preview=frame, record_stage=stage)
        child = self.session.process
        self.assertNotIn(self.req.prompt, ' '.join(child.args))
        self.assertEqual(frame.call_args.args[0], 1)
        self.assertEqual(frame.call_args.args[1].shape, (10, 8, 3))
        self.assertFalse(frame.call_args.args[1].flags.writeable)
        self.assertTrue(result.flags.writeable)
        stage.assert_called_once_with('sd_cpp_sample', .75)
        self.assertTrue(np.all(result == 42))
        result = self.draw(replace(self.req, prompt='new', seed=7, sampler='euler'), progress=progress)
        progress.assert_called_once_with(1)
        self.assertTrue(np.all(result == 7))
        self.assertIs(child, self.session.process)

    def test_detail_requires_confirmation_for_both_attention_modes(self):
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda'):
            for mode in ('sage', 'int8'):
                with self.subTest(mode=mode), self.assertRaisesRegex(sd_cpp.BackendError, 'not confirmed'):
                    self.draw(replace(self.req, test_speed=mode))
                self.assertIsNone(self.session.process)

    def test_key_tracks_weights_and_model_replacement(self):
        adapter = self.cli.with_name('adapter.safetensors')
        adapter.touch()
        req = replace(self.req, loras=((adapter, -.25),))
        self.draw(req)
        first = self.session.process
        req = replace(req, loras=((adapter, .25),))
        self.draw(req)
        self.assertIsNotNone(first.poll())
        second = self.session.process
        req.checkpoint.write_bytes(b'changed')
        self.draw(req)
        self.assertIsNotNone(second.poll())

    def test_variations_share_runtime_but_use_each_rgb_source_and_seed(self):
        with patch.object(sd_cpp, '_run', side_effect=AssertionError('unexpected fallback')):
            for seed in (42, 43):
                source = np.full((80, 128, 3), [seed, 10, 0], np.uint8)[:, ::2]
                req = replace(self.req, init_image=source, strength=.5, seed=seed)
                self.assertTrue(np.all(self.draw(req) == seed))
                if seed == 42:
                    first = self.session.process
                self.assertIs(first, self.session.process)
            self.assertTrue(np.all(self.draw() == 42))

    def test_variation_fallback_preserves_input(self):
        source = np.full((80, 64, 3), [42, 10, 0], np.uint8)
        def fallback(command, folder, *args):
            with Image.open(folder / 'init.png') as image:
                np.testing.assert_array_equal(np.asarray(image), source)
            self.cli_result(command, folder)
        with patch.object(sd_cpp, '_run', side_effect=fallback) as cli:
            self.draw(replace(self.req, init_image=source, prompt='crash', strength=.85), warn=Mock())
            cli.assert_called_once()
            self.assertIsNone(self.session.process)

    def test_edit_schedule_matches_cli_and_custom_sigmas(self):
        source = np.zeros((80, 64, 3), np.uint8)
        for strength in (.28, .5, .85, .999, 1.):
            for scheduler in ('karras', 'ddim_uniform'):
                req = replace(self.req, strength=strength, init_image=source, scheduler=scheduler)
                args = req.arguments()
                _, job = runtime.prepare(self.library, req, True, True)
                image = job['image']
                self.assertEqual(image['sample.steps'], int(args[args.index('--steps') + 1]))
                self.assertEqual(image['strength'], float(args[args.index('--strength') + 1]))
                if scheduler == 'ddim_uniform':
                    cli = [float(s) for s in args[args.index('--sigmas') + 1].split(',')]
                    np.testing.assert_allclose(image['sample.sigmas'], cli)
                self.assertNotIn('init_image', image)

    def test_cpu_expansion_expires_with_context(self):
        model = Mock()
        model.patcher.current_device.type = 'cpu'
        self.session.keep_expansion(model)
        self.assertIsNone(self.session.take_expansion())
        self.draw()
        self.session.keep_expansion(model)
        self.assertIs(self.session.take_expansion(), model)
        self.assertIsNone(self.session.take_expansion())
        model.patcher.current_device.type = 'cuda'
        self.session.keep_expansion(model)
        self.assertIsNone(self.session.take_expansion())
        model.patcher.current_device.type = 'cpu'
        self.session.keep_expansion(model)
        self.session.release()
        self.assertIsNone(self.session.take_expansion())

    def test_kv_runtime_routes_only_supported_text_jobs(self):
        kv = self.cli.with_name('forward-kv.dll')
        kv.touch()
        kv_cli = self.cli.with_name('forward-kv.exe')
        kv_cli.touch()
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda', FOOOCUS_CPP_KV='1',
                        FOOOCUS_CPP_SPEED='', FOOOCUS_CPP_MMAP='1'):
            self.draw()
            self.assertEqual(self.session.key[0], runtime.identity(kv))
            _, job = runtime.prepare(kv, self.req, True, True)
            self.assertEqual(job['context']['attn_type'], 'flash')
            self.assertEqual(job['context']['conv_direct_mode'], 'on')
            self.assertEqual(job['image']['sample.steps'], self.req.steps)
            self.assertEqual(job['image']['sample.guidance.txt_cfg'], self.req.cfg)
            with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as runner:
                self.draw(replace(self.req, trace_cfg=True, reuse=False))
                cmd = runner.call_args.args[0]
                self.assertEqual(Path(cmd[0]), kv_cli.resolve())
                self.assertEqual(cmd[cmd.index('--attn-type') + 1], 'flash')
                self.assertEqual(cmd[cmd.index('--conv-direct') + 1], 'on')
                for opts in (dict(ucache=True), dict(vae_tiling=True)):
                    self.draw(replace(self.req, **opts))
                    self.assertEqual(self.session.key[0], runtime.identity(self.library))
                self.draw(replace(self.req, reuse=False))
                self.assertEqual(Path(runner.call_args.args[0][0]), self.cli.resolve())
            for opts in (dict(init_image=object()), dict(image_prompts=object())):
                self.assertFalse(replace(self.req, **opts).kv_enabled)
            with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='vulkan'):
                self.assertFalse(self.req.kv_enabled)
        self.draw()
        self.assertEqual(self.session.key[0], runtime.identity(self.library))

    def test_idle_process_released(self):
        with patch.object(runtime, 'IDLE_SECONDS', .1):
            started = Mock()
            self.draw(on_start=started)
            started.call_args.args[0].wait(timeout=5)
            with self.session.lock:
                self.assertIsNone(self.session.process)

    def test_idle_seconds_env_is_clamped_and_opt_in(self):
        for raw, expected in (('', 60), ('300', 300), ('5', 15), ('9999', 900), ('abc', 60)):
            with patch.dict(os.environ, FOOOCUS_CPP_IDLE=raw):
                self.assertEqual(runtime._idle_seconds(), expected)

    def test_stop_and_timeout_do_not_restart_as_cli(self):
        stop = threading.Event()
        with patch.object(sd_cpp, '_run') as cli:
            with self.assertRaises(sd_cpp.Cancelled):
                self.draw(replace(self.req, prompt='stall'), progress=lambda step: stop.set(),
                          cancelled=stop.is_set, timeout=5)
            with self.assertRaisesRegex(sd_cpp.BackendError, 'timed out'):
                self.draw(replace(self.req, prompt='stall'), timeout=.1)
            cli.assert_not_called()
        self.assertIsNone(self.session.process)

    @staticmethod
    def cli_result(command, folder, *_):
        Image.new('RGB', (64, 80)).save(folder / 'image.png')

    def test_context_failure_reports_stage_before_fallback(self):
        warn = Mock()
        with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as cli:
            self.draw(replace(self.req, prompt='load error'), warn=warn)
            cli.assert_called_once()
        self.assertIn('model loading: CPP status 1', warn.call_args.args[0])
        self.assertNotIn('load error', warn.call_args.args[0])

    def test_failed_runtime_uses_cli_and_avoids_restart_loop(self):
        warn = Mock()
        with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as cli:
            self.draw(replace(self.req, prompt='crash'), warn=warn)
            self.draw(warn=warn)
            self.assertEqual(cli.call_count, 2)
        warn.assert_called_once()
        self.assertIn('exit 1 (0x00000001)', warn.call_args.args[0])
        self.assertIsNone(self.session.process)

    def test_special_modes_and_opt_out_always_use_cli(self):
        self.draw()
        with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as cli:
            for opts in (dict(trace_cfg=True), dict(reuse=False),
                         dict(init_image=np.zeros((80, 64, 3), np.uint8), fooocus=Mock(mode='detail'),
                              mask=np.full((80, 64), 255, np.uint8))):
                self.draw(replace(self.req, **opts))
                self.assertIsNone(self.session.process)
            with patch.dict(os.environ, FOOOCUS_CPP_REUSE='0'):
                self.draw()
            self.library.unlink()
            self.draw()
            self.assertEqual(cli.call_count, 5)

    def test_cache_tiling_and_mask_reset_on_same_runtime(self):
        src = np.full((80, 64, 3), [42, 10, 0], np.uint8)
        mask = np.tile(np.array([255, 100, 0, 100], np.uint8), (80, 32))[:, ::2]
        with patch.object(sd_cpp, '_run', side_effect=AssertionError('unexpected CLI')):
            self.draw()
            child = self.session.process
            for opts in (dict(ucache=True), dict(vae_tiling=True), dict(ucache=True, vae_tiling=True),
                         dict(init_image=src, mask=mask), {}):
                req = replace(self.req, **opts)
                _, job = runtime.prepare(self.library, req, True, True)
                self.assertEqual(job['masked'], req.mask is not None)
                image = job['image']
                self.assertEqual('cache.mode' in image, req.ucache)
                if req.ucache:
                    self.assertEqual(image['cache.mode'], 'ucache')
                    self.assertEqual([image['cache.' + key] for key in
                                      ('reuse_threshold', 'start_percent', 'end_percent')], [.25, .2, .8])
                self.assertEqual('vae_tiling.enabled' in image, req.vae_tiling)
                if req.vae_tiling:
                    self.assertEqual([image['vae_tiling.' + key] for key in
                                      ('tile_size_w', 'tile_size_h', 'target_overlap')], [640, 640, .125])
                self.assertTrue(np.all(self.draw(req) == 42))
                self.assertIs(child, self.session.process)

    def test_mask_protocol_reads_one_grayscale_plane(self):
        from modules.sd_cpp_helper import read_job
        import io
        line = b'{"masked":true,"image":{"width":64,"height":80,"strength":0.5}}'
        mask = bytes(range(256)) * 20
        rgb = bytes(64 * 80 * 3)
        stream = io.BytesIO(rgb + mask + b'next')
        job = read_job(line, stream)
        self.assertEqual(job['image']['mask_image'], mask)
        self.assertNotIn('masked', job)
        self.assertEqual(stream.read(), b'next')
        with self.assertRaises(EOFError):
            read_job(line, io.BytesIO(rgb + mask[:-1]))

    def test_preview_interval_preserves_cli_step_numbers(self):
        def instant(command, cwd, **kwargs):
            self.assertEqual(command[-2:], ['--preview-interval', '3'])
            for i in range(5):
                Image.new('RGB', (8, 10)).save(cwd / (command[-3] % i))
            self.cli_result(command, cwd)
            return Mock(returncode=0, **{'poll.return_value': 0})
        with patch.dict(os.environ, FOOOCUS_CPP_PREVIEW_INTERVAL='3'):
            self.assertEqual(runtime.prepare(self.library, self.req, True, False)[1]['preview'], 3)
            frames = []
            with patch('subprocess.Popen', side_effect=instant):
                self.draw(replace(self.req, reuse=False), preview=lambda step, _: frames.append(step))
            self.assertEqual(frames, [3, 6, 9, 12, 15])

    def test_expansion_opt_out(self):
        self.draw()
        model = Mock()
        model.patcher.current_device.type = 'cpu'
        with patch.dict(os.environ, FOOOCUS_CPP_EXPANSION='0'):
            self.session.keep_expansion(model)
            self.assertIsNone(self.session.take_expansion())

    def test_parameters_match_sampler_and_scheduler(self):
        _, job = runtime.prepare(self.library, self.req, False, True)
        self.assertFalse(job['context']['run_once'])
        self.assertTrue(job['context']['enable_mmap'])
        self.assertEqual(job['image']['sample.args'], 'brownian_tree_rng=cuda')
        self.assertEqual(job['image']['sample.method'], 'dpm++2m_sde_bt')
        self.assertEqual(job['image']['sample.scheduler'], 'karras')
        tcd = replace(self.req, sampler='tcd', scheduler='tcd')
        _, job = runtime.prepare(self.library, tcd, False, False)
        self.assertEqual(job['image']['sample.eta'], .3)
        self.assertEqual(job['image']['sample.sigmas'], sd_cpp.custom_sigmas('tcd', 16, 'tcd'))
        self.assertNotIn('sample.scheduler', job['image'])

    def test_native_logs_keep_timings_and_adapter_status_only(self):
        engine = Engine.__new__(Engine)
        engine.stats = {}
        engine._log(2, b'sample completed in 750 ms', None)
        engine._log(3, b'Only (0 / 8) LoRA tensors have been applied: private', None)
        engine._log(4, b'failed to load lora private', None)
        self.assertEqual(engine.stats, dict(sample=.75, lora_warning=True, lora_error=True))
