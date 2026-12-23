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

## Progressive comparisons (experimental Python API)

Use `screen` when you only need a cheap first pass. Use `compare` to ask how
close the best superposition is to the optimal fixed-correspondence TM-score.
For the same traces and scale, every additional step keeps the largest lower
bound and smallest upper bound seen so far. Either can stay unchanged.

```python
import metrictm as tm

# X and Y have the same shape (residues, 3), in angstroms.
r = tm.compare(X, Y, molecule="protein", atol=0.02, max_seconds=0.1)
print(r.lower, r.upper, r.gap, r.stopped_by)
```

- Omit `tau` to estimate an interval. With `tau=0.8`, stop once the lower
  bound reaches 0.8 or the upper bound falls strictly below 0.8. A pair that
  remains undecided is `unresolved`. Without a threshold, `decision` is None.
- `atol` is an absolute tolerance in TM-score units. If `gap <= atol`, the
  best attained score is within this tolerance of the optimum. That need
  not settle a threshold inside the interval. With both goals the first wins.
- Set `assignment=True` to tighten the upper bound using all internal
  distances before splitting (`uv run --with 'scipy>=1.9.3'` or
  `python -m pip install 'scipy>=1.9.3'`). This solves a dense assignment
  on residue indices within each structure. Correspondence across the
  structures stays fixed. It needs quadratic memory and can take cubic
  time. The optional SciPy import and assignment are not interruptible.
- By default, try ordinary Kabsch, eight internal-distance matchings and up
  to ten reweighted updates. With a tolerance or time budget, also try up to
  256 splits of the residue score ranges. Set `max_splits` explicitly to
  change this cap. A split can launch up to ten more updates.
- `max_seconds` is a soft limit per call after initialization, checked
  between updates and splits. Use a split count for reproducible work.
  `stopped_by` reports `threshold`, `gap`, `time` or `split_limit`.
  No budget guarantees the requested accuracy.

### Resume one difficult pair

```python
search = tm.PairSearch(X, Y, molecule="protein")
first = search.advance(tau=0.8)
later = search.advance(atol=0.01, max_splits=512)
aligned_X = search.aligned  # copy of X superposed on Y, scoring later.lower
```

The session keeps the active search tree in memory. Time and split counts
in the result are cumulative. Each split stores at most two new arrays
of length L, so choose a finite cap for long chains. For a ranking against
the same reference, A outranks B if A.lower > B.upper under the same score
definition. Overlapping intervals leave the order open.

### Stream all model pairs

```python
from pathlib import Path
import csv

files = sorted(Path("examples").glob("*.pdb"))
with open("pairs.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["model_i", "model_j", "lower", "upper", "gap", "stopped_by"])
    for i, j, r in tm.compare_files(files, chain="A", atol=0.02, max_splits=64):
        writer.writerow([files[i].name, files[j].name, r.lower, r.upper, r.gap, r.stopped_by])
```

For arrays use `compare_all(coords, tau=0.8, max_splits=64)`. In threshold
mode the initial pool screen can skip pairwise work (`stopped_by="screen"`).
Its lower bound can come from the triangle inequality. Reported seconds
exclude shared screening and file loading. Omit `tau` to refine every pair.
The budget applies separately to each of N(N-1)/2 comparisons.

### Numerical scope

These are float64 estimates of mathematical bounds, without directed
rounding. They are not machine-checked certificates. The prototype uses
weighted least squares to bound each box of residue scores and evaluates
the resulting superposition on the original coordinates. It omits the
stronger verification stages from the research benchmarks. The running
time and coverage of those benchmarks do not apply to this API.
