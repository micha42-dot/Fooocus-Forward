"""CUDA diagnostics and memory policy without requiring an NVIDIA device."""
import contextlib
import ctypes as c
import io
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from modules.sd_cpp_helper import Engine, Event, Sampling, collect_profile, collect_sampling
from modules.sd_cpp import BackendError, RenderRequest, _report_timings, _run
from modules.sd_cpp_profile import Profile, report_weights, trace_native
from modules.sd_cpp_session import Session
from tools.sd_cpp import build_cuda_graphs, cuda_trace


class TestForward(unittest.TestCase):
    def test_failed_split_cli_reports_native_error_in_console(self):
        script = "print('[E] tensor shape mismatch'); raise SystemExit(1)"
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()) as console:
            with self.assertRaisesRegex(BackendError, r'exit 1.*launcher console'):
                _run([sys.executable, '-c', script, '--diffusion-model'], Path(temp),
                     lambda: False, Mock(), 4, 10)
        self.assertIn('[sd-cli] [E] tensor shape mismatch', console.getvalue())

    def test_pair_native_hook_counts_joint_calls_and_detaches(self):
        model = Mock()
        register = model.model.diffusion_model.register_forward_pre_hook
        self.assertIsNone(trace_native(model, None))
        self.assertIsNone(trace_native(model, Mock(record={})))
        register.assert_not_called()
        trace = trace_native(model, Mock(record={'comparison_id': 'pair'}))
        hook = register.call_args.args[0]
        self.assertEqual(register.call_args.kwargs, {'with_kwargs': True})
        for branches, tokens in [([1, 0], 154), ([1], 77), ([0], 154)]:
            x = Mock(shape=(len(branches), 4, 112, 144), ndim=4, dtype='torch.float16')
            context = Mock(shape=(len(branches), tokens, 2048), ndim=3)
            hook(None, (x,), dict(context=context, transformer_options={'cond_or_uncond': branches}))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            trace.close()
        register.return_value.remove.assert_called_once_with()
        self.assertIn('calls=3, joint CFG calls=1', output.getvalue())
        self.assertIn('batch=2 tokens=154 input=torch.float16', output.getvalue())

    def test_debug_level_only_for_cuda_or_profile_pairs(self):
        req = RenderRequest(Path(__file__), 'a', 'b', 896, 1152, 1, 30, 4,
                            'dpmpp_2m_sde_gpu', 'karras', 2, trace_cfg=True)
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda'):
            os.environ.pop('FOOOCUS_CPP_PROFILE', None)
            self.assertIn('--log-level', req.arguments())
            os.environ['FOOOCUS_CPP_DEVICE'] = 'vulkan'
            self.assertNotIn('--log-level', req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_PROFILE='0'):
            self.assertIn('--verbose', req.arguments())
            self.assertNotIn('--log-level', req.arguments())
        with patch.dict(os.environ, FOOOCUS_CPP_PROFILE='1'):
            args = req.arguments()
            self.assertEqual(args[args.index('--log-level') + 1], 'debug')
            self.assertNotIn('--verbose', args)
            from dataclasses import replace
            self.assertNotIn('--log-level', replace(req, trace_cfg=False).arguments())

    def test_image_protocol_exact_read_and_truncation(self):
        from modules.sd_cpp_helper import read_job
        line = b'{"image":{"width":64,"height":64,"strength":0.5}}'
        expected = bytes(range(256)) * 48
        stream = io.BytesIO(expected + b'next\n')
        self.assertEqual(read_job(line, stream)['image']['init_image'], expected)
        self.assertEqual(stream.readline(), b'next\n')
        with self.assertRaises(EOFError):
            read_job(line, io.BytesIO(expected[:-1]))
        with self.assertRaises(ValueError):
            read_job(line.replace(b'64', b'5000'), io.BytesIO())

    def test_pair_cpp_counts_graphs_and_staging_only_during_sampling(self):
        log = io.BytesIO(b'[D] private prompt\n[V] LoRA apply mode: merge\n'
                         b'[D] unet executing segment 1/5: private\n'
                         b'[I] sampling started: steps=2\n'
                         b'[D] weight residency staged compute params (  8.00 MB, 4 tensors, 2 blocks) to CUDA0\n'
                         b'[D] unet executing segment 1/2: block\n[D] unet executing segment 2/2: block\n'
                         b'\r  |=>  | 1/2 - 2.45s/it\r[D] unet executing segment 1/1: block\n'
                         b'[D] weight residency staged compute params (  1.25 MB, 4 tensors, 2 blocks) to CUDA0\n'
                         b'[I] sample completed in 3.45 s\n[D] unet executing segment 1/6: block\n')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            _report_timings(log, 2, None, trace_cfg=True, profile=True)
        text = output.getvalue()
        self.assertIn('LoRA=merge, UNet graph starts=2, max segments=2', text)
        self.assertIn('staged MiB=9.25, staged after step 1 MiB=1.25', text)
        self.assertNotIn('private', text)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            _report_timings(log, 2, None, trace_cfg=True)
        self.assertNotIn('[Compare]', output.getvalue())

    def test_expansion_respects_model_budget_and_cpu(self):
        session = Session()
        session.process = Mock()
        session.release = Mock()
        patcher = Mock()
        patcher.model_size.return_value = 100
        manager = Mock()
        manager.minimum_inference_memory.return_value = 300
        patcher.load_device.type = 'cpu'
        session.before_expansion(patcher, manager)
        manager.get_free_memory.assert_not_called()
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='cuda'):
            patcher.load_device.type = 'cuda'
            manager.get_free_memory.return_value = 431
            session.before_expansion(patcher, manager)
            session.release.assert_not_called()
            manager.get_free_memory.return_value = 430
            session.before_expansion(patcher, manager)
            session.release.assert_called_once()
            manager.get_free_memory.side_effect = RuntimeError()
            session.before_expansion(patcher, manager)
            self.assertEqual(session.release.call_count, 2)
        with patch.dict(os.environ, FOOOCUS_CPP_DEVICE='vulkan'):
            session.before_expansion(patcher, manager)
            self.assertEqual(session.release.call_count, 3)

    def test_step_mean_excludes_first_and_tracks_sampling_window(self):
        engine = Engine.__new__(Engine)
        engine.send = Mock()
        engine.stats = {}
        for step, duration in enumerate((0., 8., 1., 2., 3.)):
            record = Sampling(1, duration)
            event = Event(b'sampling', b'', b'steps', step, 4, c.addressof(record))
            engine._progress(c.pointer(event), None)
            self.assertEqual(engine.sampling, step < 4)
        self.assertEqual(engine.stats, {'first': 8., 'step_mean': 2.})
        self.assertEqual(engine.send.call_count, 4)

    def test_missing_monitor_thread_does_not_break_generation(self):
        profile = Profile()
        with patch('threading.Thread.start', side_effect=RuntimeError()):
            profile.step(1, 3)
            profile.close()
            self.assertIsNone(profile.thread)

    def test_kv_counts_only_reused_projections(self):
        engine = Engine.__new__(Engine)
        engine.stats = {}
        for msg in (b'Forward KV hit: slot=0, projections=140', b'Forward KV hit: slot=1, projections=140',
                    b'Forward KV hit: slot=5, projections=140', b'Forward KV hit: private'):
            engine._log(2, msg, None)
        self.assertEqual(engine.stats, {'kv_reused': 280, 'kv_hits_0': 140, 'kv_hits_1': 140})
        log = io.BytesIO(b'[I] sampling started: steps=2\n[I] Forward KV hit: slot=0, projections=140\n'
                         b'[I] sample completed in 1.0 s\n[I] Forward KV hit: slot=1, projections=140\n')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            _report_timings(log, 2, None, trace_cfg=True)
        self.assertIn('[CPP KV] Reused projections=140', output.getvalue())

    def test_kv_reports_slots_and_budget_without_raw_messages(self):
        from modules.sd_cpp_helper import report_kv
        engine = Engine.__new__(Engine)
        engine.stats = {}
        messages = [b'Forward KV store: slot=0, tokens=154', b'Forward KV store: slot=1, tokens=385',
                    b'Forward KV hit: slot=0, projections=140', b'Forward KV hit: slot=1, projections=140',
                    b'Forward KV skip: tokens=400, reason=budget', b'Forward KV skip: tokens=400, reason=budget',
                    b'Forward KV skip: tokens=88, reason=slots', b'Forward KV skip: tokens=9, reason=private']
        for message in messages:
            engine._log(2, message, None)
        with contextlib.redirect_stdout(io.StringIO()) as dll:
            report_kv(engine.stats)
        log = io.BytesIO(b'[I] sampling started: steps=2\n' + b''.join(b'[I] ' + m + b'\n' for m in messages))
        with contextlib.redirect_stdout(io.StringIO()) as cli:
            _report_timings(log, 2, None)
        self.assertEqual(cli.getvalue(), dll.getvalue())
        self.assertIn('slot 0 (154 tokens)=140, slot 1 (385 tokens)=140', dll.getvalue())
        self.assertIn('skipped (budget)=2, last tokens=400', dll.getvalue())
        self.assertIn('skipped (slots)=1, last tokens=88', dll.getvalue())
        self.assertNotIn('private', dll.getvalue())

    def test_batch_evidence_is_recorded_and_cache_reporting_is_numeric(self):
        for line, expected in [(b'[V] batching compatible positive and negative UNet branches', 'confirmed'),
                               (b'', 'unconfirmed')]:
            counter = Mock()
            _report_timings(io.BytesIO(line), 2, None, trace_cfg=True, record_counter=counter)
            counter.assert_called_once_with('cpp_cfg_batch_' + expected)
        engine = Engine.__new__(Engine)
        engine.profile, engine.sampling, engine.stats = True, False, {}
        for msg in (b'Using INT8 attention in the diffusion model', b'Spectrum enabled - w: 1',
                    b'Spectrum skipped 5/30 steps', b'UCache skipped 3/30 steps'):
            engine._log(2, msg, None)
        self.assertEqual(engine.stats, dict(int8=True, spectrum=True, spectrum_skipped=5,
                                            spectrum_total=30, spectrum_unit='steps', ucache_skipped=3))

    def test_spectrum_dgl_counters_match_cli_and_helper(self):
        from modules.sd_cpp_helper import report_spectrum
        for line, expected in [(b'Spectrum reused 16/30 predictor evaluations', '16/30 evaluations'),
                               (b'Spectrum reused 0/59 predictor evaluations', '0/59 evaluations'),
                               (b'Spectrum reused 45/30 predictor evaluations', 'unavailable'),
                               (b'Spectrum reused private', 'unavailable')]:
            messages = [b'Spectrum enabled - warmup: 4 logical steps', line + b' --- spectrum_cache.cpp:45']
            engine = Engine.__new__(Engine)
            engine.stats = {}
            for msg in messages:
                engine._log(2, msg, None)
            with contextlib.redirect_stdout(io.StringIO()) as dll:
                report_spectrum(engine.stats)
            log = io.BytesIO(b''.join(b'[I] ' + m + b'\n' for m in messages))
            with contextlib.redirect_stdout(io.StringIO()) as cli:
                _report_timings(log, 30, None)
            self.assertEqual(dll.getvalue(), cli.getvalue())
            self.assertIn('forecasts=' + expected, dll.getvalue())
            self.assertNotIn('private', dll.getvalue())

    def test_profile_only_extracts_known_fields(self):
        stats = {}
        for msg in (b'split prompt "private" to 12 tokens', b'batching compatible positive and negative UNet branches',
                    b'conditioning cache hit', b'LoRA apply mode: merge',
                    b'flash attention auto: CUDA0 -> on (CUDA MMA)', b'conv2d direct auto: CUDA0 -> off',
                    b'ggml: compute: CUDA graph warmup complete', b'ggml: compute: CUDA graph warmup reset'):
            collect_profile(stats, msg)
        self.assertEqual(stats, dict(flash='CUDA0 on', conv2d='CUDA0 off', hits=1, batch=True,
                                     lora_mode='merge', graph_warmup=1, graph_reset=1))
        for msg in (b'unet compute buffer size: 12.30 MB(VRAM) on CUDA0 (peak across 7 segments)',
                    b'unet segmented execution (first graph, 7 segments), 100.00 MiB read from model files, 92.15 MiB uploaded',
                    b'weight residency staged compute params (  1.25 MB, 4 tensors, 2 blocks) to CUDA0, taking 0.02s',
                    b'weight residency evicted 4.50 MiB of staged weights on CUDA0'):
            collect_sampling(stats, msg)
        self.assertEqual(stats['segments'], 7)
        self.assertEqual(stats['first_graph_upload_mib'], 92.15)
        self.assertEqual(stats['workspace_mib'], 12.3)
        self.assertEqual(stats['staging_mib'], 1.25)
        self.assertEqual(stats['eviction_events'], 1)
        self.assertNotIn('private', repr(stats))

    def test_profile_stops_and_reports_missing_counters(self):
        profile = Profile()
        def fake_probe(stop, samples):
            samples['gpu'].extend([42, 44])
            samples['free'].append(321)
            stop.wait(2)
        with patch('modules.sd_cpp_profile.probe_nvml', fake_probe):
            profile.step(1, 3)
            profile.step(3, 3)
            profile.close()
            self.assertFalse(profile.thread.is_alive())
        request = Mock(width=64, height=64, sampling_steps=3, loras=[], prompt='private', hires=None)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            profile.report({}, request)
            Profile().report({}, request)
        self.assertIn('avg=43.0', output.getvalue())
        self.assertIn('unavailable', output.getvalue())
        self.assertNotIn('private', output.getvalue())

    def test_storage_uses_only_unet_header(self):
        weights = Mock()
        weights.get_slice.return_value.get_dtype.return_value = 'F16'
        with contextlib.redirect_stdout(io.StringIO()) as output:
            report_weights(weights, ['model.diffusion_model.block', 'first_stage_model.vae'])
        weights.get_slice.assert_called_once_with('model.diffusion_model.block')
        self.assertIn('F16=1', output.getvalue())

    def test_graph_build_keeps_other_runtime_files(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with ZipFile(root / 'test.zip', 'w') as package:
                package.writestr('cuda/ggml-cuda.dll', b'old')
                package.writestr('cuda/ggml-base.dll', b'base')
                package.writestr('Start-CPP.bat', b'launcher')
            alternate = root / 'candidate.dll'
            alternate.write_bytes(b'new')
            stage = root / 'graphs'
            build_cuda_graphs.stage(root / 'test.zip', alternate, stage)
            self.assertEqual((stage / 'ggml-cuda.dll').read_bytes(), b'new')
            self.assertEqual((stage / 'ggml-base.dll').read_bytes(), b'base')
            self.assertFalse((stage / 'Start-CPP.bat').exists())
            with self.assertRaises(FileExistsError):
                build_cuda_graphs.stage(root / 'test.zip', alternate, stage)
        args = build_cuda_graphs.cmake_args('source', 'build')
        self.assertIn('-DGGML_CUDA_GRAPHS=ON', args)
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES=' + build_cuda_graphs.ARCHITECTURES, args)
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES=89', build_cuda_graphs.cmake_args('source', 'build', '89'))
        self.assertEqual(sum('GGML_MAX_NAME=160' in arg for arg in args), 3)

    def test_trace_distinguishes_kernel_time_and_transfers(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        with self.assertRaises(ValueError):
            cuda_trace.summarize(db)
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES(1, 'gemm'), (2, 'flash');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, demangledName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0, 1000000, 1), (1000000, 4000000, 2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(0, 1000000, 1, 1048576);
        """)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            cuda_trace.summarize(db)
        text = output.getvalue()
        self.assertLess(text.index('flash'), text.index('gemm'))
        self.assertIn('75.0%', text)
        self.assertIn('Host -> GPU: 1 copies, 1.0 MiB', text)


    def test_phase_buckets_attribute_transfers_and_switch_states(self):
        engine = Engine.__new__(Engine)
        engine.send = Mock()
        engine.profile = True
        engine.sampling = False
        engine.step_times = []
        engine.stats = {}
        engine.phase = 'load'
        log = engine._log
        log(2, b'weight residency staged compute params (  10.50 MB, 4 tensors, 2 blocks) to CUDA0', None)
        engine.phase = 'encode'  # generate() switches here once the context exists
        log(2, b'encode_prompt completed in 400 ms', None)
        log(2, b'sampling started: steps=3', None)
        log(2, b'weight residency evicted 2.00 MiB of staged weights on CUDA0', None)
        log(2, b'unet compute buffer size: 500.00 MB(VRAM) on CUDA0 (peak across 2 segments)', None)
        record = Sampling(1, 1.5)
        event = Event(b'sampling', b'', b'steps', 1, 3, c.addressof(record))
        engine._progress(c.pointer(event), None)
        log(2, b'weight residency staged compute params (   2.00 MB, 1 tensors, 1 blocks) to CUDA0', None)
        log(2, b'weight residency evicted 1.00 MiB of staged weights on CUDA0', None)
        log(2, b'sample completed in 2.5 s', None)
        log(2, b'weight residency staged compute params (   4.00 MB, 1 tensors, 1 blocks) to CUDA0', None)
        log(2, b'sampling started: steps=3', None)
        self.assertEqual(engine.phase, 'decode')
        phases = engine.stats['phases']
        self.assertEqual(phases['load'], {'staging_mib': 10.5})
        self.assertNotIn('encode', phases)
        self.assertEqual(phases['first'], {'eviction_events': 1, 'segments': 2, 'workspace_mib': 500.0})
        self.assertEqual(phases['steps'], {'staging_mib': 2.0, 'eviction_events': 1})
        self.assertEqual(phases['decode'], {'staging_mib': 4.0})
        # The aggregate keeps its previous meaning: sampling-window totals only.
        self.assertEqual(engine.stats['staging_mib'], 6.0)
        self.assertEqual(engine.stats['eviction_events'], 1)

    def test_hires_phase_and_step_number_use_the_native_pass(self):
        from modules.sd_cpp_finish import HighRes, HIGH_RES
        engine = Engine.__new__(Engine)
        engine.send = Mock()
        engine.profile, engine.sampling, engine.phase = True, False, 'decode'
        engine.step_times, engine.stats, engine.hires_base = [], {}, 8
        record = Sampling(2, 1.5)
        for step in (0, 1):
            event = Event(b'sampling', b'', b'steps', step, 8, c.addressof(record))
            engine._progress(c.pointer(event), None)
        engine._log(2, b'weight residency evicted 1.00 MiB of staged weights on CUDA0', None)
        engine.send.assert_called_once_with('step', 9)
        self.assertEqual(engine.stats['phases']['hires']['eviction_events'], 1)
        req = RenderRequest(Path(__file__), 'a', 'b', 1152, 896, 1, 8, 4, 'euler', 'karras', 2,
                            hires=HighRes(next(iter(HIGH_RES))))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            Profile().report(engine.stats, req)
        self.assertIn('1152 x 896 -> 1728 x 1344 16 steps', output.getvalue())
        self.assertIn('transfers High-Res: evictions=1', output.getvalue())

    def test_profile_report_lists_phase_transfers_without_empty_phases(self):
        profile = Profile()
        request = Mock(width=64, height=64, sampling_steps=3, loras=[], hires=None)
        info = {'phases': {'first': {'staging_mib': 2.5, 'segments': 2, 'eviction_events': 1},
                           'steps': {'eviction_events': 4},
                           'decode': {}}}
        with contextlib.redirect_stdout(io.StringIO()) as output:
            profile.report(info, request)
        text = output.getvalue()
        self.assertIn('transfers first step: staged MiB=2.5, evictions=1, segments=2', text)
        self.assertIn('transfers later steps: evictions=4', text)
        self.assertNotIn('transfers decode', text)
        self.assertNotIn('transfers load', text)
