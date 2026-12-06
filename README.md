# MetricTM

Screen RNA or protein models of the same target for pairs that can attain a specified TM-score under fixed residue correspondence. For each pair, MetricTM reports a score interval and one of three decisions. It uses a shared pose, scores to the first model and internal distances from eight residue matchings.

## Try the four-structure example

From the repository root, install the project and run the example with uv:

```bash
uv sync --locked --extra structures
uv run --locked metrictm examples/{a,b,c,d}.pdb --chain A --tau 0.8
```

With pip (Python 3.9 or later), use `python -m pip install '.[structures]'`
inside your environment and run the same `metrictm` command. For NumPy-only
workflows use `python -m pip install .` or `uv sync --locked --no-dev`.
Coordinates are sufficient for screening; Gemmi reads PDB/mmCIF files.

The example files contain synthetic four-residue traces. The CSV indices follow the input order, starting at zero. Pair (0,3) is accepted because the traces agree up to translation. Pair (0,2) is rejected because its upper bound falls below 0.8. Pair (0,1) is also rejected at the standard four-residue RNA scale.

## Screen your models

Supply one single-model PDB or mmCIF file per prediction, in the desired order. Select the same chain in every file. The reader checks that the ordered residue names, author residue numbers and insertion codes match. It detects RNA (A, C, G, U) or protein (20 standard amino acids) from the chain and reads one C3′ or Cα atom per residue, respectively. It skips water and rejects mixed chains. For modified residues, different numbering or alternate atom locations, prepare a trace with an explicit correspondence and use the NumPy input.

```bash
metrictm model1.cif model2.cif --chain A --tau 0.8
metrictm pool.npz --tau 0.8
```

The NPZ must contain a finite array named `coords` with shape (models, residues, 3). Coordinates are in angstroms. MetricTM chooses the [US-align final-score scale](https://github.com/pylelab/USalign/blob/master/param_set.h) from the polymer type and common residue count. Plain coordinates have no residue names and default to RNA. For a protein Cα array use `metrictm pool.npz --molecule protein`. With no input files the built-in demo uses NumPy alone.

For the optimal fixed-correspondence score, `accept` means the lower bound reaches the cutoff, `reject` means the upper bound falls strictly below it and `unresolved` means further investigation is needed. These are floating-point screening decisions. The tool does not search all rigid motions or compute a consensus structure. All model pairs are enumerated.

## Python API

```python
from pathlib import Path
from metrictm import screen_files

paths = sorted(Path("examples").glob("*.pdb"))
for pair in screen_files(paths, chain="A", tau=0.8):
    print(paths[pair.i].name, paths[pair.j].name, pair.decision, pair.lower, pair.upper)
```

For coordinates already in memory, call `screen(coords, tau=0.8)`.
For a protein array, pass `molecule="protein"`.
Both interfaces return an iterator of `PairResult(i, j, decision, reason, lower, upper)`
in the same order as the CLI. Indices refer to your input order.

## Tests

```bash
uv run --locked python -m unittest discover -s tests
```

## License

[MIT License](LICENSE). Copyright (c) 2026 MetricTM contributors.
