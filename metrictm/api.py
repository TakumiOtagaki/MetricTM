"""Public interfaces for screening fixed-correspondence model pools."""
from itertools import combinations
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple, Optional, Union

import numpy as np

from .centers import center_pair_bounds
from .core import fit, matching_upper, score
from .structure_input import read_pool


class PairResult(NamedTuple):
    """One pair of zero-based input indices and its optimal-score bounds."""
    i: int
    j: int
    decision: str
    reason: str
    lower: float
    upper: float


def _reference_features(coords, seed=20261206):
    rng = np.random.default_rng(seed)
    length = coords.shape[1]
    reference = coords[rng.integers(len(coords))]
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2)
                      for _ in range(8)])
    lengths = np.linalg.norm(coords[:, edges[:, :, 0]] - coords[:, edges[:, :, 1]], axis=-1)
    return reference, lengths


def index(coords, seed=20261206):
    reference, lengths = _reference_features(coords, seed)
    return np.stack([fit(model, reference) for model in coords]), lengths


def _standard_scale(length, molecule):
    """Final-score normalization for fixed-length RNA or protein traces (US-align)."""
    if molecule == 'protein':
        return 0.5 if length <= 21 else max(0.5, 1.24 * (length - 15)**(1/3) - 1.8)
    for maximum, scale in ((11, 0.3), (15, 0.4), (19, 0.5), (23, 0.6), (29, 0.7)):
        if length <= maximum:
            return scale
    return 0.6 * np.sqrt(length - 0.5) - 2.5


def screen(coords, d: Optional[float] = None, tau: float = 0.8, *, molecule: str = 'rna') -> Iterator[PairResult]:
    """Screen an (N,L,3) array in angstroms using the length-dependent scale for molecule.

    For unlabeled protein coordinates, pass molecule='protein'. An explicit d
    overrides the standard scale (angstroms).
    Every model must have the same ordered sites. Results are yielded once per
    unordered pair, in index order. Validation occurs when iteration begins.
    A pair is accepted at lower >= tau and rejected at upper < tau.
    """
    coords, d = _validate_pool(coords, d, tau, molecule)
    poses, features = index(coords)
    # Use model 0 as the predeclared representative. Each spoke gets one fit.
    spokes = {(0,j): score(fit(coords[j], coords[0]), coords[0], d)
              for j in range(1,len(coords))}
    inferred = center_pair_bounds(spokes, tau)
    for i,j in combinations(range(len(coords)), 2):
        if (i,j) in inferred:
            lower, center = inferred[i,j]
            yield PairResult(i, j, 'accept', f'center_{center}', lower, 1.0)
            continue
        lower = score(poses[i], poses[j], d)
        reason = 'common_pose'
        if (i,j) in spokes and spokes[i,j] > lower:
            lower, reason = spokes[i,j], 'spoke_pose'
        upper = matching_upper(features[i], features[j], coords.shape[1], d)
        if lower >= tau:
            state = 'accept'
        elif upper < tau:
            state, reason = 'reject', 'two_site_upper'
        else:
            state, reason = 'unresolved', 'interval_contains_cutoff'
        yield PairResult(i, j, state, reason, float(lower), float(upper))


def screen_files(files: Iterable[Union[str, Path]], *, d: Optional[float] = None, tau: float = 0.8,
                 chain: Optional[str] = None, molecule: Optional[str] = None) -> Iterator[PairResult]:
    """Read one pool NPZ or ordered single-model PDB/mmCIF files and screen it.

    For structure files, supply the same chain ID for every model.
    Residue names select RNA or protein automatically. NPZ defaults to RNA.
    The file reader checks that residue names, IDs and order match.
    """
    if isinstance(files, (str, Path)):
        raise ValueError('provide a sequence of paths, e.g. [path]')
    coords, detected = read_pool([Path(path) for path in files], chain)
    if detected is not None and molecule is not None and detected != molecule:
        raise ValueError(f'selected chain is {detected}, requested {molecule}')
    return screen(coords, d, tau, molecule=detected or ('rna' if molecule is None else molecule))


def _validate_pool(coords, d, tau, molecule):
    coords = np.asarray(coords, dtype=np.float64)
    if (coords.ndim != 3 or coords.shape[-1] != 3 or min(coords.shape[:2]) < 2
            or not np.isfinite(coords).all()
            or not 0 <= tau <= 1):
        raise ValueError('need finite (N,L,3) coordinates, N,L >= 2, d > 0 and 0 <= tau <= 1')
    if molecule not in ('rna', 'protein'):
        raise ValueError("molecule must be 'rna' or 'protein'")
    if d is None:
        d = _standard_scale(coords.shape[1], molecule)
    elif not np.isfinite(d) or d <= 0:
        raise ValueError('d must be finite and positive')
    return coords, d
