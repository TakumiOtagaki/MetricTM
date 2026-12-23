import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gemmi


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples'


def run_cli(files, *options):
    return subprocess.run(
        [sys.executable, str(ROOT / 'screen_pool.py'), *map(str, files),
         '--chain', 'A', *options],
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
                         ['reject', 'reject', 'accept'])

    def test_detects_protein_from_residues(self):
        with TemporaryDirectory() as folder:
            files = []
            for name in 'ab':
                source = (EXAMPLES / f'{name}.pdb').read_text()
                for base, amino in zip('ACGU', ('ALA', 'CYS', 'GLY', 'VAL')):
                    source = source.replace(f" C3' {base:>3} A", f" CA  {amino} A")
                path = Path(folder) / f'{name}.pdb'
                path.write_text(source)
                files.append(path)
            auto = run_cli(files)
            self.assertEqual(auto.returncode, 0, auto.stderr)
            self.assertEqual(auto.stdout, run_cli(files, '--d', '0.5').stdout)
            self.assertNotEqual(auto.stdout, run_cli(files, '--d', '0.3').stdout)
            self.assertNotEqual(run_cli(files, '--molecule', 'rna').returncode, 0)
            cif = Path(folder) / 'protein.cif'
            gemmi.read_structure(str(files[0])).make_mmcif_document().write_file(str(cif))
            self.assertEqual(auto.stdout, run_cli([cif, files[1]]).stdout)
            files[0].write_text(source.replace(" CA  ALA A", " C3'   A A"))
            self.assertIn('mixed RNA/protein', run_cli(files).stderr)

    def test_mismatched_residue_is_rejected(self):
        original = EXAMPLES / 'a.pdb'
        with TemporaryDirectory() as folder:
            changed = Path(folder) / 'changed.pdb'
            changed.write_text(original.read_text().replace('  A A   1', '  U A   1'))
            result = run_cli([original, changed])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('residue identities', result.stderr)
        self.assertFalse(result.stdout)

    def test_progressive_files(self):
        from metrictm import compare_files
        files = sorted(EXAMPLES.glob('*.pdb'))
        rows = list(compare_files(files, chain='A', tau=.8, max_splits=4))
        self.assertEqual(len(rows),6)
        self.assertEqual([r.decision for _,_,r in rows[:3]], ['reject','reject','accept'])
