# MetricTM

Screen RNA models of the same target for pairs that can attain a specified TM-score under fixed residue correspondence. For each pair, MetricTM reports a score interval and one of three decisions. It uses a shared pose, scores to the first model and internal distances from eight residue matchings.

## Try the four-structure example

From the repository root, with Python 3.9 or later:

```bash
python3 -m pip install numpy gemmi
python3 screen_pool.py examples/{a,b,c,d}.pdb --chain A --d 1 --tau 0.8 > decisions.csv
cat decisions.csv
```

The example files contain synthetic four-residue traces. The CSV indices follow the input order, starting at zero. Pair (0,3) is accepted because the traces agree up to translation. Pair (0,2) is rejected because its upper bound falls below 0.8. Pair (0,1) remains unresolved because its interval contains the cutoff.

## Screen your models

Supply one single-model PDB or mmCIF file per prediction, in the desired order. Select the same RNA chain in every file. The reader checks that the ordered residue names, author residue numbers and insertion codes match. It reads one C3' atom per A, C, G or U residue and skips water. For modified residues, different numbering or alternate C3' locations, prepare a trace with an explicit correspondence and use the NumPy input.

```bash
python3 screen_pool.py model1.cif model2.cif --chain A --d 0.6 --tau 0.8
python3 screen_pool.py pool.npz --d 0.6 --tau 0.8
```

The NPZ must contain a finite array named `coords` with shape (models, residues, 3). Coordinates and the shared distance scale `--d` are in angstroms. Set the scale for your comparison (0.6 Å is the RNA scale used for a 22-residue trace in the paper). With no input files the built-in demo uses NumPy alone.

For the optimal fixed-correspondence score, `accept` means the lower bound reaches the cutoff, `reject` means the upper bound falls strictly below it and `unresolved` means further investigation is needed. These are floating-point screening decisions. The tool does not search all rigid motions or compute a consensus structure. All model pairs are enumerated.

## Tests

```bash
python3 -m pip install scipy
python3 -m unittest discover -s tests
```
