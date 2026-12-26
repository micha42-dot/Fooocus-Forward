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
    for index, (width, height) in enumerate(job.get('ref_sizes', [])):
        raw = sys.stdin.buffer.read(width * height * 3)
        if raw != bytes([index, image['seed'], 230]) * (width * height):
            sys.exit(4)
    if image['prompt'] == 'no tensor lists' and job.get('ref_sizes'):
        send('error', 'reference images: RuntimeError')
        sys.exit(0)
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
    send('image', {'sample': .75}, image.get('hires.target_width', image['width']),
         image.get('hires.target_height', image['height']), image['seed'] % 256)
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

    def test_hires_is_per_image_and_preserves_a_warm_session(self):
        from modules.sd_cpp_finish import HIGH_RES, HighRes
        req = replace(self.req, width=128, height=256, vae_tiling=True)
        self.draw(req)
        first = self.session.process
        self.assertIsNotNone(first)
        for method, factor in HIGH_RES.items():
            current = replace(req, hires=HighRes(method, .31, 7))
            w, h = int(128 * factor), int(256 * factor)
            self.assertEqual(self.draw(current).shape, (h, w, 3))
            self.assertIs(self.session.process, first)
            self.assertEqual(current.sampling_steps, 23)
            image = runtime.prepare(self.library, current, False, False)[1]['image']
            self.assertTrue(image['hires.enabled'] and image['vae_tiling.enabled'])
            self.assertEqual(image['hires.upscaler'], 'latent')
            self.assertEqual((image['width'], image['height'], image['sample.steps']), (128, 256, 16))
            self.assertEqual((image['hires.steps'], image['hires.denoising_strength']), (7, .31))
        self.assertEqual(self.draw(req).shape, (256, 128, 3))
        self.assertIs(self.session.process, first)

    def test_hires_cli_and_helper_progress_for_equal_and_different_pass_lengths(self):
        import ctypes as c
        from modules.sd_cpp_helper import Event, Sampling
        from modules.sd_cpp_finish import HIGH_RES, HighRes
        for extra in (3, 8):
            req = replace(self.req, width=128, height=128, steps=8, reuse=False,
                          hires=HighRes(next(iter(HIGH_RES)), .3, extra))
            counts = [(n, total) for total in (8, extra) for n in range(1, total + 1)]
            expected = list(range(1, 9 + extra))

            def instant(command, cwd, stdout, **kwargs):
                for flag, value in [('--width', '128'), ('--steps', '8'), ('--hires-steps', str(extra)),
                                    ('--hires-denoising-strength', '0.3'), ('--hires-upscaler', 'Latent'),
                                    ('--hires-width', '192'), ('--hires-height', '192')]:
                    self.assertEqual(command[command.index(flag) + 1], value)
                stdout.write(''.join(f'| {n}/{total} - 1s/it ' for n, total in counts).encode())
                stdout.flush()
                Image.new('RGB', (192, 192)).save(cwd / 'image.png')
                return Mock(returncode=0, **{'poll.return_value': 0})

            progress = []
            with patch('subprocess.Popen', side_effect=instant):
                self.assertEqual(self.draw(req, progress=progress.append).shape, (192, 192, 3))
            self.assertEqual(progress, expected)
            engine = Engine.__new__(Engine)
            engine.stats, engine.step_times, engine.send = {}, [], Mock()
            engine.hires_base = 8
            for index, (n, total) in enumerate(counts):
                stats = Sampling(1 if index < 8 else 2, 2. if index < 8 else 1.)
                event = Event(b'sampling', None, None, n, total, c.addressof(stats))
                engine._progress(c.pointer(event), None)
            self.assertEqual([call.args[1] for call in engine.send.call_args_list], expected)
            self.assertEqual(engine.stats['first'], 2.)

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
        counter = Mock()
        result = self.draw(preview=frame, record_stage=stage, record_counter=counter)
        counter.assert_called_once_with('cpp_context_start')
        child = self.session.process
        self.assertNotIn(self.req.prompt, ' '.join(child.args))
        self.assertEqual(frame.call_args.args[0], 1)
        self.assertEqual(frame.call_args.args[1].shape, (10, 8, 3))
        self.assertFalse(frame.call_args.args[1].flags.writeable)
        self.assertTrue(result.flags.writeable)
        stage.assert_called_once_with('sd_cpp_sample', .75)
        self.assertTrue(np.all(result == 42))
        result = self.draw(replace(self.req, prompt='new', seed=7, sampler='euler'), progress=progress,
                           record_counter=counter)
        counter.assert_called_with('cpp_context_reuse')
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

    def test_experimental_lora_reuse_changes_only_weights_and_never_ignores_file_changes(self):
        adapter = self.cli.with_name('adapter.safetensors')
        adapter.touch()
        with patch.dict(os.environ, FOOOCUS_CPP_LORA_REUSE='1'):
            first = None
            for weight in (.7, .3, .7):
                req = replace(self.req, loras=((adapter, weight),))
                _, job = runtime.prepare(self.library, req, False, False)
                self.assertEqual(job['image']['loras'], [(str(adapter.resolve()), weight)])
                self.draw(req)
                if first is None:
                    first = self.session.process
                self.assertIs(self.session.process, first)
            adapter.write_bytes(b'changed')
            self.draw(req)
            self.assertIsNotNone(first.poll())
            second = self.session.process
            self.draw(self.req)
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
            counters = []
            self.draw(replace(self.req, prompt='load error'), warn=warn, record_counter=counters.append)
            self.assertEqual(counters, ['cpp_cli_fallback', 'cpp_cli'])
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

    def test_references_change_per_job_without_model_reload(self):
        for family in (*sd_cpp.FLUX_BACKENDS, sd_cpp.Z_IMAGE):
            steps, scheduler = sd_cpp.SPLIT_BACKENDS[family]
            plain = replace(self.req, split_backend=family, cfg=1., clip_skip=1, sampler='euler',
                            scheduler=scheduler, steps=steps, negative='', llm=self.req.checkpoint, vae=self.library)
            self.draw(plain)
            child = self.session.process
            with self.subTest(family=family), patch.object(sd_cpp, '_run', side_effect=AssertionError('unexpected CLI')):
                for seed in (41, 42):
                    refs = (np.full((32, 96, 3), [0, seed, 230], np.uint8)[:, ::2],
                            np.full((16, 64, 3), [1, seed, 230], np.uint8))
                    req = replace(plain, seed=seed, references=refs)
                    if family == sd_cpp.Z_IMAGE or seed == 42:
                        req = replace(req, init_image=np.full((80, 64, 3), [seed, 10, 0], np.uint8),
                                      mask=np.tile(np.array([255, 0], np.uint8), (80, 32)), strength=.5)
                    _, job = runtime.prepare(self.library, req, True, False)
                    self.assertEqual(job['ref_sizes'], [[48, 32], [64, 16]])
                    self.assertNotIn('ref_images', job['image'])
                    self.assertTrue(np.all(self.draw(req) == seed))
                    self.assertIs(child, self.session.process)
                self.draw(plain)
                self.assertIs(child, self.session.process)

    def test_reference_tensor_lifetime_and_protocol(self):
        import io
        from modules.sd_cpp_helper import read_job, options
        rgb, mask = bytes(64 * 64 * 3), bytes(64 * 64)
        refs = [bytes(range(256)) * n for n in (3, 6)]
        line = b'{"masked":true,"image":{"width":64,"height":64,"strength":0.5},"ref_sizes":[[16,16],[32,16]]}'
        raw = rgb + mask + b''.join(refs)
        stream = io.BytesIO(raw + b'next')
        job = read_job(line, stream)
        self.assertEqual(stream.read(), b'next')
        self.assertEqual(job['image']['ref_images'], [(16, 16, 3, refs[0]), (32, 16, 3, refs[1])])
        for bad in (line.replace(b'32,16', b'5000,16'), line.replace(b'32,16', b'32,-1')):
            with self.assertRaises(ValueError):
                read_job(bad, io.BytesIO(raw))
        with self.assertRaises(EOFError):
            read_job(line, io.BytesIO(raw[:-1]))
        lib = Mock()
        lib.sd_tensor_create.side_effect = [11, 12, 13, 14]
        lib.sd_opt_set_tensor.return_value = lib.sd_opt_set_tensors.return_value = 0
        lib.sd_opt_set_int.return_value = lib.sd_opt_set_float.return_value = 0
        handle = options(lib, lambda: 10, job['image'])
        self.assertEqual(handle, 10)
        _, name, tensors, count = lib.sd_opt_set_tensors.call_args.args
        self.assertEqual((name, list(tensors), count), (b'ref_images', [13, 14], 2))
        self.assertEqual([x.args[0] for x in lib.sd_tensor_free.call_args_list], [11, 12, 13, 14])
        lib.sd_tensor_free.reset_mock()
        lib.sd_tensor_create.side_effect = [15, None]
        with self.assertRaises(ValueError):
            options(lib, lambda: 20, dict(ref_images=job['image']['ref_images']))
        lib.sd_tensor_free.assert_called_once_with(15)
        lib.sd_opt_free.assert_called_once_with(20)

    def test_missing_reference_support_falls_back_only_for_reference_jobs(self):
        plain = replace(self.req, split_backend=sd_cpp.FLUX_KLEIN, cfg=1., clip_skip=1, sampler='euler',
                        scheduler='flux2', steps=4, negative='', llm=self.req.checkpoint, vae=self.library)
        refs = (np.full((16, 16, 3), [0, 42, 230], np.uint8),)
        missing = replace(plain, prompt='no tensor lists', references=refs)
        with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as cli:
            self.draw(missing, warn=Mock())
            self.assertIsNone(self.session.process)
            self.draw(plain)
            self.assertIsNotNone(self.session.process)
            cli.assert_called_once()

    def test_direct_output_buffer_rejects_truncation_and_preserves_frame_lifetime(self):
        import ctypes as c
        import io
        import queue
        raw = (c.c_ubyte * 6)(1, 2, 3, 4, 5, 6)
        engine = Engine.__new__(Engine)
        engine.lib = Mock()
        engine.lib.sd_tensor_type.return_value = 1
        engine.lib.sd_tensor_rank.return_value = 3
        engine.lib.sd_tensor_dim.side_effect = [3, 2, 1]
        engine.lib.sd_tensor_byte_size.return_value = 6
        engine.lib.sd_tensor_data.return_value = c.addressof(raw)
        width, height, view = engine._pixels(1)
        self.assertEqual((width, height), (2, 1))
        self.assertTrue(view.readonly)
        raw[0] = 9
        self.assertEqual(view[0], 9)
        for size in (5, 6):
            reader = io.BytesIO(b'["image",{},2,1]\n' + view[:size])
            pipe = Mock(stdin=io.BytesIO(), stdout=reader)
            events = queue.SimpleQueue()
            runtime.exchange(pipe, b'{}\n', False, events)
            kind, _, pixels = events.get_nowait()
            if size == 5:
                self.assertEqual(kind, 'failed')
                self.assertIsNone(pixels)
            else:
                self.assertEqual(kind, 'image')
                self.assertTrue(pixels.flags.writeable)
                self.assertEqual(pixels.tobytes(), bytes(raw))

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
