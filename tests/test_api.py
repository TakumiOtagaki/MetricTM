from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from metrictm import PairResult, screen, screen_files
from metrictm.cli import demo


class ScreeningAPI(unittest.TestCase):
    def test_array_and_npz(self):
        coords = demo()
        rows = list(screen(coords.tolist(), d=1))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(isinstance(row, PairResult) for row in rows))
        self.assertEqual({row.decision for row in rows}, {'reject', 'unresolved', 'accept'})
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'models.npz'
            np.savez(path, coords=coords)
            self.assertEqual(rows, list(screen_files([str(path)], d=1)))

    def test_standard_scale_matches_explicit_scale(self):
        rng = np.random.default_rng(6)
        cases = {
            'rna': [(11, .3), (12, .4), (15, .4), (16, .5), (19, .5), (20, .6),
                    (23, .6), (24, .7), (29, .7), (30, .6 * np.sqrt(29.5) - 2.5)],
            'protein': [(21, .5), (22, 1.24 * 7**(1/3) - 1.8),
                        (120, 1.24 * 105**(1/3) - 1.8)],
        }
        for molecule, scales in cases.items():
            for length, scale in scales:
                with self.subTest(molecule=molecule, length=length):
                    coords = rng.normal(size=(2, length, 3))
                    self.assertEqual(list(screen(coords, molecule=molecule)),
                                     list(screen(coords, d=scale)))

    def test_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            list(screen(np.zeros((2, 1, 3)), d=1))
