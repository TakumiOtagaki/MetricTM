# MetricTM

[![Zenodo DOI for v0.1.1](https://zenodo.org/badge/DOI/10.5281/zenodo.25857179.svg)](https://doi.org/10.5281/zenodo.25857179)

Screen RNA or protein models of the same target for pairs that can attain a specified TM-score under fixed residue correspondence. For each pair, MetricTM reports a score interval and one of three decisions. It uses a shared pose, scores to the first model and internal distances from eight residue matchings.

## Try the four-structure example

From the repository root, install the project and run the example with uv. For progressive score intervals, see [the Python modes](#progressive-comparisons-experimental-python-api).

```bash
uv sync --locked --extra structures
uv run --locked metrictm examples/{a,b,c,d}.pdb --chain A --tau 0.8
```

With pip (Python 3.9 or later), use `python -m pip install '.[structures]'`
inside your environment and run the same `metrictm` command. For array-based
workflows use `python -m pip install .` or `uv sync --locked --no-dev`.
NumPy and SciPy are installed by default. Coordinates are sufficient for screening. Gemmi reads PDB/mmCIF files.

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

## Citation

See [CITATION.cff](CITATION.cff) for the software citation. The [benchmark repository](https://github.com/TakumiOtagaki/MetricTMBenchmarks) contains the experiments and the independent verification code used in the manuscript.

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
- Choose one of the following presets. The first goal met stops the search,
  even if some of the work in the table remains.

| Mode | Starts for reweighted Kabsch | Dense assignment | Total score box splits |
|---|---:|---|---:|
| `fast` | 1 | no | 0 |
| `standard` (default) | 5 | yes | 16 |
| `thorough` | 5 | yes | 256 |

All modes use eight sets of disjoint residue pairs. The first superposition
uses all residues and the four additional starts use evenly spaced half-chain
windows. Each start gets up to ten full-chain updates. Dense assignment
optimizes the weights of internal distances and leaves correspondence
between structures fixed. It takes quadratic memory and up to cubic time.
A split can launch additional updates from a better superposition.

- `max_splits` explicitly overrides the preset with an **additional** number
  of splits for this call. `assignment` overrides the dense assignment switch.
- `max_seconds` is a soft limit per call after initialization, checked
  between updates and splits. Use a split count for reproducible work.
  `stopped_by` reports `threshold`, `gap`, `time` or `split_limit`.
  No budget guarantees the requested accuracy.

### Resume one difficult pair

```python
search = tm.PairSearch(X, Y, molecule="protein")
r = search.advance(mode="fast")
if r.gap > 0.05:
    r = search.advance(mode="standard")
if r.gap > 0.01:
    r = search.advance(mode="thorough")
print(r.tm_score, r.upper)  # r.tm_score == r.lower
aligned_X = r.g(X)
R, t = r.g.rotation, r.g.translation
# Equivalently, aligned_X = X @ R.T + t
```

Each result saves the best rigid motion found so far, including when the
search stops early. The motion maps X into the coordinate frame of Y.
Apply it to all atoms of X with `r.g(all_atoms_X)` if the search used a
subset of atoms. The reported score refers to the original matched sites.
It is a lower bound on the optimum. A later call to `advance` leaves
earlier results unchanged. `search.aligned` always gives the latest placement.
The same `r.g` and `r.tm_score` are available from `tm.compare(X, Y)`.

Modes are cumulative. Moving from standard to thorough adds at most 240
splits. Calling the same mode twice after exhausting it adds no work.
The gap checks above are caller choices. A jump straight to standard runs
all its stages unless a goal or the time budget stops it earlier.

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
    for i, j, r in tm.compare_files(files, chain="A", atol=0.02, mode="standard"):
        writer.writerow([files[i].name, files[j].name, r.lower, r.upper, r.gap, r.stopped_by])
```

For arrays use `compare_all(coords, tau=0.8)`. In threshold
mode the initial pool screen can skip pairwise work (`stopped_by="screen"`).
For each pair (i, j), r.g maps model i onto model j. Even for a pair
accepted through a shared pivot, we compose the motions and score the
result directly. The lightweight `screen` API still returns bounds only
and can use the triangle inequality without scoring that placement. Reported seconds
exclude shared screening and file loading. Omit `tau` to refine every pair.
The budget applies separately to each of N(N-1)/2 comparisons.

### Numerical scope

These are float64 estimates of mathematical bounds, without directed
rounding. They are not machine-checked certificates. The prototype uses
weighted least squares to bound each box of residue scores and evaluates
the resulting superposition on the original coordinates. It omits the
stronger verification stages from the research benchmarks. The running
time and coverage of those benchmarks do not apply to this API.

### Exact threshold checks for tiny examples

Install optional dependencies with `uv sync --locked --extra exact` or
`python -m pip install '.[exact]'`. None of the three modes calls an exact
solver automatically. Use the original coordinates, including all digits
of interest. This check concerns a fixed correspondence.

```python
import metrictm as tm

X = [[0, 0, 0], [1, 0, 0]]
Y = [[0, 0, 0], [2, 0, 0]]
for tau in ("0.8", "0.800000000000000001"):
    r = tm.decide_exact(X, Y, tau=tau, d=1, backend="cad", max_seconds=10)
    print(r.decision, r.reason)  # accept at equality, reject just above
```

The decision asks whether **any** proper rotation and translation attain a
score **at least** tau. It does not compute the optimum or return a pose.
Numbers are read as rationals via their string representations, so use
decimal strings to preserve input precision. Omitting d uses the exact
RNA or protein scale, including the positive algebraic root for long chains.

- `backend="nlsat"` (default for this function) uses Z3 for nonlinear real
  feasibility. An auxiliary variable per site avoids expanding the product
  of the denominators.
- `backend="cad"` is an experimental reference implementation of
  cylindrical algebraic decomposition. It clears positive denominators,
  projects polynomial coefficients and rank conditions using SymPy, then
  uses Z3 to isolate and sample real roots and intervening intervals.
  Two sites reduce to a translation along a line. At tau=1, subtracting
  the first pair eliminates translation and quaternion constraints become
  linear before normalization.
- Either method can take prohibitive time and memory, even for short chains.
  The default timeout is five seconds including worker startup. A timeout
  or an inconclusive solver response returns `unresolved`. Setting
  `max_seconds=None` removes the timeout and is discouraged. The worker
  has no separate memory cap. Do not use this option for routine pool scans.
- Run the optional tests with
  `uv run --locked --extra exact --extra structures python -m unittest discover -s tests`.

### Can one more reweighted Kabsch step rule out optimality?

```python
check = tm.check_optimality(X, Y, R, t, molecule="protein")
if check.status == "not_optimal":
    print(check.score, check.updated_score, check.gain)
    aligned = X @ check.updated_rotation.T + check.updated_translation
```

Here the supplied motion acts on column vectors as R x + t. For arrays of
already superposed points, use `tm.check_optimality(search.aligned, Y)` with
the same molecule and scale as the search. In this case the returned motion
is relative to the already superposed coordinates.

With squared scaled residuals z and scores q = 1/(1+z), a global maximizer
must minimize the sum of q² z with its own weights q² held fixed.
The check runs one weighted Kabsch step. In exact arithmetic the actual
score gain is at least `tangent_gain`, the decrease of that weighted sum
divided by the number of residues. We compare scores, since two different
rotations can give the same optimum.

- `not_optimal` means the updated score improved by more than `atol`
  (default 1e-10). This is a floating-point diagnostic.
- `inconclusive` means no such improvement was observed. Even an exact
  fixed point can be suboptimal. For sites at ±1 and ±2 on the same axis
  with d=1, the identity scores 0.5 and is stationary under this update.
  Translating by one unit gives 0.6.

This check concerns one pose, independent of any threshold. It cannot
bound how much a different search might improve the score.
