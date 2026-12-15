"""Texture statistics must separate structured detail from grain without torch."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.detail_report import compare_details, high_pass, measure


def striped(size=256, period=7):
    """Coherent fine texture: soft horizontal stripes on a smooth background."""
    y = np.arange(size, dtype=np.float32)
    stripes = 12 * np.sin(2 * np.pi * y / period)
    return np.clip(96 + stripes[:, None] + np.zeros((size, size), np.float32), 0, 255)


def noisy(size=256, seed=7):
    """Incoherent grain at a similar energy level."""
    generator = np.random.default_rng(seed)
    return np.clip(96 + generator.normal(0, 5, (size, size)), 0, 255).astype(np.float32)


def save(array, path):
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(path, format='PNG')


class TestDetailReport(unittest.TestCase):
    def test_stripes_carry_more_coherence_than_grain(self):
        stripes, grain = measure(striped(), 64), measure(noisy(), 64)
        stripe_coherence = np.median([tile['coherence'] for tile in stripes.values()])
        grain_coherence = np.median([tile['coherence'] for tile in grain.values()])
        self.assertGreater(stripe_coherence, grain_coherence + .5)
        self.assertGreater(stripe_coherence, .5)
        self.assertLess(grain_coherence, .1)

    def test_blurred_candidate_reports_texture_deficit_with_tile_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            reference, candidate = Path(folder) / 'ref.png', Path(folder) / 'cand.png'
            sharp = striped()
            save(sharp, reference)
            save(sharp - .8 * high_pass(sharp), candidate)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                ref_tiles, cand_tiles = compare_details(reference, candidate, tile=64)
            text = output.getvalue()
            self.assertIn('Texture RMS median', text)
            self.assertIn('largest texture deficit', text)
            self.assertIn('x 0..64, y 0..64', text)
            self.assertIn('candidate carries 80% of the reference', text)
            self.assertLess(cand_tiles[(0, 0)]['texture'], ref_tiles[(0, 0)]['texture'])

    def test_identical_images_have_no_deficit(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / 'a.png', Path(folder) / 'b.png'
            save(striped(), first)
            save(striped(), second)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                compare_details(first, second, tile=64)
            self.assertIn('No texture deficit', output.getvalue())

    def test_crop_focuses_both_images_and_rejects_outside_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / 'a.png', Path(folder) / 'b.png'
            save(striped(), first)
            save(noisy(), second)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                compare_details(first, second, tile=32, crop=(64, 64, 128, 128))
            self.assertIn('crop (64, 64, 128, 128)', output.getvalue())
            with self.assertRaises(SystemExit):
                compare_details(first, second, tile=32, crop=(64, 64, 512, 512))
            with self.assertRaises(SystemExit):
                compare_details(first, second, tile=32, crop=(64, 64, 100, 512))

    def test_size_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / 'a.png', Path(folder) / 'b.png'
            save(striped(256), first)
            save(striped(128), second)
            self.assertRaises(SystemExit, compare_details, first, second, tile=64)
