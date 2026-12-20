import hashlib
import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules import external_api, performance_metrics
from tools.performance_report import compare, compare_images, summarize, workload_key


class TestPerformanceReport(unittest.TestCase):
    def test_image_hash_uses_original_storage_for_contiguous_rgb_and_handles_crops(self):
        metrics = object.__new__(performance_metrics.GenerationMetrics)
        metrics.record = {'images': []}
        rgb = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
        for pixels in (rgb, rgb[:, 1:-1], rgb[::-1]):
            with patch.object(performance_metrics.hashlib, 'sha256', wraps=hashlib.sha256) as digest:
                metrics.image('example.png', pixels)
                if pixels.flags.c_contiguous:
                    self.assertIs(digest.call_args.args[0].obj, pixels)
            self.assertEqual(metrics.record['images'][-1]['sha256'], hashlib.sha256(pixels.tobytes()).hexdigest())

    def test_comparison_only_matches_complete_pairs_with_identical_workloads(self):
        def run(pair, label, seconds, status='complete', seed=42):
            return dict(comparison_id=pair, label=label, workload={'seed': seed}, status=status,
                        total_seconds=seconds, images=[dict(path=f'{pair}.{label}')], peak_rss_mb=125)

        records = [run('a', 'native', 10), run('a', 'cpp', 5),
                   run('b', 'native', 20), run('b', 'cpp', 10),
                   run('c', 'native', 200), run('c', 'cpp', 1, 'cancelled'),
                   run('d', 'native', 100), run('e', 'cpp', 1),
                   run('f', 'native', 100), run('f', 'cpp', 1, seed=43)]
        with patch('tools.performance_report.compare_images', return_value=None) as images:
            baseline, candidate, speedup, _ = compare(records, 'native', 'cpp')
        self.assertEqual((baseline['runs'], candidate['runs'], speedup), (2, 2, 2))
        self.assertEqual(baseline['median_peak_rss_mb'], 125)
        self.assertEqual([c.args for c in images.call_args_list], [('a.native', 'a.cpp'), ('b.native', 'b.cpp')])

    def test_comparison_memory_samples_child_and_stops(self):
        child = SimpleNamespace(pid=123, poll=lambda: None)
        import threading
        sampled = threading.Event()

        def memory(pid=None):
            if pid == 123:
                sampled.set()
            return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=(2 if pid else 1) * 1024**2))

        with patch.dict('sys.modules', psutil=SimpleNamespace(Process=memory, Error=OSError)):
            monitor = performance_metrics.ComparisonMemory()
            try:
                monitor.child = child
                self.assertTrue(sampled.wait(3))
            finally:
                peak = monitor.finish()
            self.assertFalse(monitor.thread.is_alive())
            self.assertEqual(peak, 3)

    def test_stripes_match_full_precision_metrics_with_partial_last_block(self):
        rng = np.random.default_rng(42)
        a = rng.integers(0, 256, (1067, 509, 3), dtype=np.uint8)
        b = rng.integers(0, 256, a.shape, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            first, second = [os.path.join(directory, name) for name in ('a.png', 'b.png')]
            Image.fromarray(a).save(first)
            Image.fromarray(b).save(second)
            score = compare_images(first, second)
            delta = a.astype(float) - b
            self.assertAlmostEqual(score['mae'], np.mean(np.abs(delta)))
            self.assertAlmostEqual(score['psnr'], 20 * np.log10(255 / np.sqrt(np.mean(delta ** 2))))
            self.assertEqual(compare_images(first, first), dict(mae=0., psnr=float('inf')))

    def test_bad_image_does_not_discard_timings_or_remaining_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            broken, intact = [os.path.join(directory, name) for name in ('broken.png', 'intact.png')]
            with open(broken, 'wb') as target:
                target.write(b'corrupt')
            Image.new('RGB', (4, 4), 'red').save(intact)
            base = dict(label='base', workload={'steps': 30}, total_seconds=10, status='complete',
                        images=[{'path': intact}, {'path': intact}])
            candidate = dict(base, label='new', total_seconds=5, images=[{'path': broken}, {'path': intact}])
            with patch('sys.stderr') as report:
                _, _, speedup, scores = compare([base, candidate], 'base', 'new')
                self.assertIn('broken.png', str(report.write.call_args_list))
            self.assertEqual(speedup, 2)
            self.assertEqual(len(scores), 1)

    def test_benchmark_separates_api_models_styles_and_layouts_without_logging_prompts(self):
        task = SimpleNamespace(
            prompt='private text', negative_prompt='private negative', seed=42, style_selections=['Random Style'],
            composition=None, translate_prompts=False, read_wildcards_in_order=False, disable_seed_increment=False,
            base_model_name=external_api.API_BASE_MODEL, api_model='model-one', api_provider='provider',
            api_enhance_prompt=False, api_creativity='medium', api_refine_strength=.3, fal_api_key='api-secret',
            refiner_model_name='local', refiner_swap_method='joint', performance_selection=SimpleNamespace(value='Speed'),
            aspect_ratios_selection='1024x1024', image_number=1, steps=30, sampler_name='euler', scheduler_name='normal',
            cfg_scale=4, clip_skip=2, vae_name='Default', loras=[], input_image_checkbox=False,
            uov_method='disabled', enhance_checkbox=False)

        def run(label='new', text='private resolved'):
            metrics = performance_metrics.GenerationMetrics(task, label)
            with patch.object(performance_metrics, 'current_metrics', return_value=metrics):
                performance_metrics.record_prompts([dict(task_seed=42, styles=['Comic'], positive=[text], negative=[])])
                if task.composition:
                    performance_metrics.record_composition(task.composition)
            result = metrics.finish('complete')
            result['total_seconds'] = 20 if label == 'base' else 5
            self.assertNotIn('private', json.dumps(result))
            self.assertNotIn('api-secret', json.dumps(result))
            return result

        base = run('base')
        self.assertEqual(compare([base, run()], 'base', 'new')[2], 4)
        self.assertIsNone(compare([base, run(text='changed')], 'base', 'new')[2])
        for field, value in (('api_model', 'model-two'), ('api_provider', 'another'),
                             ('style_selections', []), ('api_refine_strength', .5)):
            with self.subTest(field=field), patch.object(task, field, value):
                self.assertIsNone(compare([base, run()], 'base', 'new')[2])
        task.base_model_name = 'local'
        task.composition = dict(enabled=True, boxes=[dict(x=0, y=0, w=.5, h=1, prompt='private box')])
        base = run('base')
        task.api_model = 'ignored'
        self.assertEqual(workload_key(base), workload_key(run()))
        task.composition['boxes'][0]['x'] = .5
        self.assertIsNone(compare([base, run()], 'base', 'new')[2])

    def test_speedup_requires_shared_completed_workloads(self):
        def run(label, steps, seconds, status='complete'):
            return dict(label=label, workload={'steps': steps}, total_seconds=seconds, status=status)

        records = [run('base', 60, 100), run('new', 4, 1),
                   run('base', 4, 1, 'error'), run('new', 60, 1, 'cancelled')]
        self.assertIsNone(compare(records, 'base', 'new')[2])
        records.extend([run('base', 10, 4), run('base', 10, 8), run('new', 10, 3),
                        run('base', 20, 20), run('new', 20, 5)])
        # Per-workload factors are 6/3 and 20/5, independent of repetition count.
        self.assertEqual(compare(records, 'base', 'new')[2], 3.0)

    def test_summarizes_completed_runs(self):
        records = [
            {'status': 'complete', 'total_seconds': 4.0, 'peak_vram_mb': 1000},
            {'status': 'complete', 'total_seconds': 2.0, 'peak_vram_mb': 800},
            {'status': 'error', 'total_seconds': 1.0, 'peak_vram_mb': 200},
        ]
        summary = summarize(records)

        self.assertEqual(summary['runs'], 2)
        self.assertEqual(summary['median_seconds'], 3.0)
        self.assertEqual(summary['median_peak_vram_mb'], 900.0)

    def test_workload_key_ignores_optimization_configuration(self):
        workload = {
            'prompt_hash': 'abc', 'seed': 1, 'model': 'm', 'refiner': 'None',
            'performance': 'Speed', 'resolution': '1024x1024', 'images': 1,
            'steps': 30, 'sampler': 'euler', 'scheduler': 'karras', 'cfg': 4.0,
            'clip_skip': 2,
        }
        first = {'workload': workload, 'configuration': {'unet_cache': 'off'}}
        second = {'workload': workload, 'configuration': {'unet_cache': 'balanced'}}
        self.assertEqual(workload_key(first), workload_key(second))

    def test_image_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            reference_path = os.path.join(directory, 'reference.png')
            candidate_path = os.path.join(directory, 'candidate.png')
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(reference_path)
            Image.fromarray(np.ones((8, 8, 3), dtype=np.uint8)).save(candidate_path)

            score = compare_images(reference_path, candidate_path)

        self.assertEqual(score['mae'], 1.0)
        self.assertGreater(score['psnr'], 40.0)


if __name__ == '__main__':
    unittest.main()
