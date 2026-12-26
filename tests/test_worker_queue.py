import ast
import io
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from modules.worker_queue import TaskEvents, WorkerQueue
from modules import sd_cpp


ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, **scope):
    tree = ast.parse((ROOT / path).read_bytes())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


class Task:
    def __init__(self):
        self.args = [True]
        self.yields = TaskEvents()
        self.renderer = sd_cpp.NATIVE
        self.results = []
        self.processing = False
        self.last_stop = False


class TestWorkerQueue(unittest.TestCase):
    def test_ui_keeps_images_across_text_updates_and_short_bursts(self):
        task = Task()
        task.renderer = sd_cpp.SD_CPP
        for i, image in enumerate(['first', None, 'second', 'third', None]):
            task.yields.append(['preview', (i, 'step', image)])
        task.yields.append(['finish', ['final']])
        generate = load_function(
            'webui.py', 'generate_clicked', worker=SimpleNamespace(AsyncTask=Task, async_tasks=Mock()),
            modules=SimpleNamespace(html=Mock()), gr=SimpleNamespace(update=lambda **kwargs: kwargs), sd_cpp=sd_cpp,
            time=SimpleNamespace(sleep=Mock(), perf_counter=time.perf_counter),
            args_manager=SimpleNamespace(args=SimpleNamespace(
                disable_enhance_output_sorting=True, disable_image_log=False)))
        updates = list(generate(task))
        self.assertEqual([frame['value'] for _, frame, _, _ in updates if frame.get('value')],
                         ['first', 'second', 'third'])
        self.assertEqual(updates[-1][-1]['value'], ['final'])
        task.renderer = sd_cpp.NATIVE
        for i, image in enumerate(['first', 'second', 'third']):
            task.yields.append(['preview', (i, 'step', image)])
        task.yields.append(['finish', ['final']])
        updates = list(generate(task))
        self.assertEqual([frame['value'] for _, frame, _, _ in updates if frame.get('value')], ['third'])
        generate.__globals__['time'].sleep.assert_not_called()

    def test_ui_finishes_after_startup_failure_and_retries_only_on_new_request(self):
        attempts = []

        def worker(queue):
            attempts.append(1)
            if len(attempts) == 1:
                raise FileNotFoundError('missing checkpoint')
            job = queue.take()
            job.results.append('success')
            queue.finish(job)

        queue = WorkerQueue(worker)
        ui = SimpleNamespace(Warning=Mock(), update=lambda **kwargs: kwargs)
        generate = load_function(
            'webui.py', 'generate_clicked', worker=SimpleNamespace(AsyncTask=Task, async_tasks=queue), sd_cpp=sd_cpp,
            modules=SimpleNamespace(html=Mock()), gr=ui,
            time=time,
            args_manager=SimpleNamespace(args=SimpleNamespace(
                disable_enhance_output_sorting=True, disable_image_log=False)))
        with patch('threading.excepthook') as hook:
            self.assertEqual(list(generate(Task()))[-1][-1]['value'], [])
            ui.Warning.assert_called_once()
            self.assertIn('could not start', ui.Warning.call_args.args[0])
            self.assertEqual(queue.state, 'failed')
            self.assertEqual(len(attempts), 1)
            self.assertEqual(list(generate(Task()))[-1][-1]['value'], ['success'])
            self.assertEqual(len(attempts), 2)
            hook.assert_called_once()

    def test_pending_stop_and_worker_exit_finish_each_task_once(self):
        release = threading.Event()
        started = threading.Event()

        def worker(queue):
            active = queue.take()
            active.processing = True
            active.results.append('partial')
            started.set()
            release.wait(5)
            # Simulate an unexpected exit outside the task exception handler.

        queue = WorkerQueue(worker)
        active, queued, stopped = Task(), Task(), Task()
        queue.submit(active)
        self.assertTrue(started.wait(5))
        queue.submit(queued)
        queue.submit(stopped)
        queue.cancel_pending(stopped)
        self.assertEqual(stopped.yields.take(True, 1), ('finish', []))
        release.set()
        for task in (active, queued):
            self.assertEqual(task.yields.take(True, 5)[0], 'error')
            expected = ['partial'] if task is active else []
            self.assertEqual(task.yields.take(True, 5), ('finish', expected))
            self.assertFalse(task.processing)
        for task in (active, queued, stopped):
            with self.assertRaises(TimeoutError):
                task.yields.take(True, 0)

    def test_inputs_released_on_finish_cancel_and_startup_failure(self):
        release = load_function('modules/async_worker.py', 'release_inputs')
        for action in ('finish', 'cancel', 'startup'):
            with self.subTest(action=action):
                task = Task()
                task.release_inputs = lambda: release(task)
                task.fal_api_key = task.replicate_api_key = 'private'
                task.uov_input_image = task.enhance_input_image = object()
                task.inpaint_input_image = task.inpaint_mask_image_upload = object()
                task.cn_tasks = {'reference': [object()]}
                task.results = ['kept.png']
                queue = WorkerQueue(None)
                if action == 'finish':
                    queue.finish(task)
                elif action == 'cancel':
                    task.last_stop = 'stop'
                    queue.submit(task)
                else:
                    with patch('threading.Thread.start', side_effect=RuntimeError()), patch('traceback.print_exc'):
                        queue.submit(task)
                    self.assertEqual(task.yields.take(True, 0)[0], 'error')
                self.assertEqual(task.yields.take(True, 0), ('finish', ['kept.png']))
                self.assertEqual(task.fal_api_key, '')
                self.assertEqual(task.replicate_api_key, '')
                self.assertEqual(task.cn_tasks, {})
                for field in ('uov_input_image', 'inpaint_input_image', 'inpaint_mask_image_upload', 'enhance_input_image'):
                    self.assertIsNone(getattr(task, field))

    def test_slow_consumer_releases_old_frames_across_results_without_losing_events(self):
        import weakref
        events = TaskEvents()
        refs = []
        for i in range(60):
            frame = np.full((2, 2, 3), i, dtype=np.uint8)
            refs.append(weakref.ref(frame))
            events.append(['preview', (i, 'image', frame)])
            events.append(['preview', (i, 'status', None)])
            if i % 15 == 14:
                events.append(['results', [i]])
        events.append(['warning', 'warning'])
        events.append(['error', 'error'])
        events.append(['finish', ['final']])
        self.assertEqual([i for i, ref in enumerate(refs) if ref() is not None], list(range(55, 60)))
        received, images = [], []
        while True:
            kind, data = events.take(True, 0)
            if kind != 'preview':
                received.append((kind, data))
            elif data[2] is not None:
                images.append(data[0])
            if kind == 'finish':
                break
        self.assertEqual(images, list(range(55, 60)))
        self.assertEqual(received, [('results', [i]) for i in (14, 29, 44, 59)] + [
            ('warning', 'warning'), ('error', 'error'), ('finish', ['final'])])

    def test_gradio_state_copies_and_progress_messages_are_independent(self):
        from copy import deepcopy
        events = TaskEvents()
        clone = deepcopy(events)
        for i in range(1000):
            clone.append(['preview', (i, 'progress', None)])
        self.assertEqual(clone.take(True, 0), ('preview', (999, 'progress', None)))
        for queue in (events, clone):
            with self.assertRaises(TimeoutError):
                queue.take(True, 0)

    def test_grid_skips_mixed_sizes_before_decoding_and_pads_the_last_row(self):
        grid = load_function('modules/async_worker.py', 'build_image_wall',
                             np=np, os=os, math=math, Image=Image)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'source.png'
            Image.new('RGB', (4, 3), 'red').save(path)
            task = Task()
            task.results = [path, np.zeros((3, 5, 3), np.uint8)]
            with patch.object(np, 'asarray', side_effect=AssertionError('premature decode')):
                grid(task)
            self.assertEqual(len(task.results), 2)
            cell = np.full((3, 4, 3), 91, np.uint8)
            task.results = [path, cell, cell]
            grid(task)
            wall = task.results[-1]
            self.assertEqual(wall.shape, (6, 8, 3))
            self.assertEqual(wall[0, 0].tolist(), [255, 0, 0])
            self.assertTrue(np.all(wall[3:, :4] == 91))
            self.assertFalse(wall[3:, 4:].any())

    def test_progress_png_roundtrips_noncontiguous_pixels(self):
        from base64 import b64decode
        from io import BytesIO
        postprocess = load_function('modules/gradio_hijack.py', 'postprocess',
                                    np=np, _Image=Image, Path=Path)
        pixels = np.random.default_rng(42).integers(0, 256, (88, 123, 3), dtype=np.uint8)[:, ::-1]
        url = postprocess(SimpleNamespace(fast_preview=True), pixels)
        prefix, content = url.split(',', 1)
        self.assertEqual(prefix, 'data:image/png;base64')
        with Image.open(BytesIO(b64decode(content))) as decoded:
            np.testing.assert_array_equal(decoded, pixels)

    def test_grid_reads_unicode_paths_as_rgb_and_skips_unreadable_files(self):
        grid = load_function('modules/async_worker.py', 'build_image_wall',
                             np=np, os=os, math=math, Image=Image)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'Grüner Baum' / '東京'
            directory.mkdir(parents=True)
            first, second = directory / 'red.png', directory / 'blue.png'
            Image.new('RGBA', (4, 3), 'red').save(first)
            Image.new('RGB', (4, 3), 'blue').save(second)
            task = Task()
            task.results = [str(first), str(second)]
            grid(task)
            self.assertEqual(task.results[-1].shape, (3, 8, 3))
            self.assertEqual(task.results[-1][0, 0].tolist(), [255, 0, 0])
            self.assertEqual(task.results[-1][0, -1].tolist(), [0, 0, 255])
            second.write_bytes(b'broken')
            task.results = task.results[:2]
            grid(task)
            self.assertEqual(task.results, [str(first), str(second)])

    def test_grid_reuses_and_closes_header_handles(self):
        grid = load_function('modules/async_worker.py', 'build_image_wall',
                             np=np, os=os, math=math, Image=Image)
        with tempfile.TemporaryDirectory() as root:
            paths = []
            for name, color in (('red.png', 'red'), ('blue.png', 'blue')):
                path = Path(root) / name
                Image.new('RGB', (4, 3), color).save(path)
                paths.append(path)
            task = Task()
            task.results = paths
            opened = []
            real_open = Image.open

            def tracking_open(*args, **kwargs):
                source = real_open(*args, **kwargs)
                opened.append(source)
                return source

            with patch.object(Image, 'open', side_effect=tracking_open):
                grid(task)
            self.assertEqual(len(opened), 2)
            self.assertTrue(all(getattr(source, 'fp', None) is None or source.fp.closed
                                for source in opened))
            self.assertEqual(task.results[-1].shape, (3, 8, 3))

    def test_grid_error_reporting_survives_strict_cp1252(self):
        import sys

        grid = load_function('modules/async_worker.py', 'build_image_wall',
                             np=np, os=os, math=math, Image=Image)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'Grüner Baum' / '東京' / 'broken.png'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'broken')
            task = Task()
            task.results = [str(path), str(path)]
            stream = io.TextIOWrapper(io.BytesIO(), encoding='cp1252', errors='strict')
            with patch.object(sys, 'stdout', stream):
                grid(task)
                stream.flush()
            self.assertEqual(task.results, [str(path), str(path)])
            self.assertIn(b'Image grid', stream.buffer.getvalue())
