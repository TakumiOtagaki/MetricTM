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

    def test_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            list(screen(np.zeros((2, 1, 3)), d=1))
