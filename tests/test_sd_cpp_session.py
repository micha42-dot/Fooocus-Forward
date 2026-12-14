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

    def test_reuse_includes_fresh_prompts_seeds_and_previews(self):
        frame, stage, progress = Mock(), Mock(), Mock()
        result = self.draw(preview=frame, record_stage=stage)
        child = self.session.process
        self.assertNotIn(self.req.prompt, ' '.join(child.args))
        self.assertEqual(frame.call_args.args[0], 1)
        self.assertEqual(frame.call_args.args[1].shape, (10, 8, 3))
        stage.assert_called_once_with('sd_cpp_sample', .75)
        self.assertTrue(np.all(result == 42))
        result = self.draw(replace(self.req, prompt='new', seed=7, sampler='euler'), progress=progress)
        progress.assert_called_once_with(1)
        self.assertTrue(np.all(result == 7))
        self.assertIs(child, self.session.process)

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

    def test_idle_process_released(self):
        with patch.object(runtime, 'IDLE_SECONDS', .1):
            started = Mock()
            self.draw(on_start=started)
            started.call_args.args[0].wait(timeout=5)
            with self.session.lock:
                self.assertIsNone(self.session.process)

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

    def test_failed_runtime_uses_cli_and_avoids_restart_loop(self):
        warn = Mock()
        with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as cli:
            self.draw(replace(self.req, prompt='crash'), warn=warn)
            self.draw(warn=warn)
            self.assertEqual(cli.call_count, 2)
        warn.assert_called_once()
        self.assertIsNone(self.session.process)

    def test_special_modes_and_opt_out_always_use_cli(self):
        self.draw()
        with patch.object(sd_cpp, '_run', side_effect=self.cli_result) as cli:
            for opts in (dict(trace_cfg=True), dict(ucache=True), dict(vae_tiling=True),
                         dict(reuse=False), dict(init_image=np.zeros((80, 64, 3), np.uint8))):
                self.draw(replace(self.req, **opts))
                self.assertIsNone(self.session.process)
            with patch.dict(os.environ, FOOOCUS_CPP_REUSE='0'):
                self.draw()
            self.library.unlink()
            self.draw()
            self.assertEqual(cli.call_count, 7)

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
