"""Benchmark grouping must separate launcher starts without requiring torch."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.performance_report import (fairness_warnings, main, repeat_notes,
                                       split_cold_warm, stage_medians)


def record(label, seconds, *, status='complete', model='realvis', steps=30, seed=42,
           sha='a', sample=None):
    return {
        'label': label,
        'status': status,
        'total_seconds': seconds,
        'workload': {'seed': seed, 'steps': steps, 'model': model, 'images': 2},
        'stages': {'sd_cpp_sample': sample if sample is not None else seconds * 0.8},
        'images': [{'sha256': sha + str(index), 'path': f'missing-{sha}.png'} for index in range(2)],
    }


class TestBenchmarks(unittest.TestCase):
    def test_cold_warm_splits_by_contiguous_launcher_start(self):
        first, second, other, restart = record('a', 60), record('a', 40), record('b', 30), record('a', 35)
        cold, warm = split_cold_warm([first, second, other, restart])
        self.assertEqual(cold, [first, other, restart])
        self.assertEqual(warm, [second])

    def test_stage_medians_skip_incomplete_runs(self):
        runs = [record('a', 10, sample=8), record('a', 20, sample=12),
                record('a', 99, status='cancelled', sample=999)]
        self.assertEqual(stage_medians(runs), {'sd_cpp_sample': 10.0})

    def test_fairness_flags_internal_and_cross_label_differences(self):
        labels = {'base': [record('base', 10)],
                  'new': [record('new', 5, model='juggernaut'),
                          record('new', 6, model='pony')]}
        warnings = fairness_warnings(labels)
        self.assertTrue(any('model varies within the label' in warning
                            and warning.startswith('new') for warning in warnings))
        self.assertTrue(any('model differs across labels' in warning for warning in warnings))
        self.assertEqual(fairness_warnings({'base': [record('base', 10)],
                                            'new': [record('new', 5)]}), [])

    def test_repeat_notes_detect_identical_and_differing_images(self):
        runs = [record('a', 10, sha='x'), record('a', 11, sha='x'),
                record('a', 12, sha='y'), record('a', 13, seed=43, sha='z')]
        notes = repeat_notes(runs)
        self.assertIn('seed 42: 3 orders, IMAGES DIFFER', notes)
        self.assertNotIn('seed 42: 3 orders, identical images', notes)
        self.assertNotIn('seed 43: 1 orders, identical images', notes)

    def test_main_reports_cold_warm_repeat_and_fairness(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'vergleich.jsonl'
            runs = [record('base', 60, sha='x'), record('base', 40, sha='x'),
                    record('new', 30, sha='p'), record('new', 20, sha='p')]
            with log.open('w', encoding='utf-8') as stream:
                for run in runs:
                    stream.write(json.dumps(run) + '\n')
            argv = ['performance_report.py', str(log), '--baseline', 'base', '--candidate', 'new']
            with patch('sys.argv', argv):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    main()
        text = output.getvalue()
        self.assertIn('Speedup:   2.000x', text)
        self.assertIn('Speedup warm: 2.000x', text)
        self.assertIn("'runs': 1", text)
        self.assertIn("'median_seconds': 60", text)
        self.assertIn("'median_seconds': 40", text)
        self.assertIn("'sd_cpp_sample': 32.0", text)
        self.assertIn('repeat: seed 42: 2 orders, identical images', text)
        self.assertNotIn('WARNING fairness:', text)
