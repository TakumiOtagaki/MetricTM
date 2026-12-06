import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gemmi


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples'


def run_cli(files):
    return subprocess.run(
        [sys.executable, str(ROOT / 'screen_pool.py'), *map(str, files),
         '--chain', 'A', '--d', '1'],
        text=True, capture_output=True,
    )


class StructureCLI(unittest.TestCase):
    def test_pdb_and_mmcif_agree(self):
        files = [EXAMPLES / f'{name}.pdb' for name in 'abcd']
        pdb = run_cli(files)
        self.assertEqual(pdb.returncode, 0, pdb.stderr)
        with TemporaryDirectory() as folder:
            converted = []
            for path in files:
                output = Path(folder) / path.with_suffix('.cif').name
                gemmi.read_structure(str(path)).make_mmcif_document().write_file(str(output))
                converted.append(output)
            cif = run_cli(converted)
        self.assertEqual(cif.returncode, 0, cif.stderr)
        self.assertEqual(cif.stdout, pdb.stdout)
        rows = list(csv.DictReader(cif.stdout.splitlines()))
        self.assertEqual(len(rows), 6)
        self.assertEqual([row['decision'] for row in rows[:3]],
                         ['unresolved', 'reject', 'accept'])

    def test_mismatched_residue_is_rejected(self):
        original = EXAMPLES / 'a.pdb'
        with TemporaryDirectory() as folder:
            changed = Path(folder) / 'changed.pdb'
            changed.write_text(original.read_text().replace('  A A   1', '  U A   1'))
            result = run_cli([original, changed])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('residue identities', result.stderr)
        self.assertFalse(result.stdout)
