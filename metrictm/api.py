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


def index(coords, seed=20261206):
    rng = np.random.default_rng(seed)
    length = coords.shape[1]
    reference = coords[rng.integers(len(coords))]
    poses = np.stack([fit(model, reference) for model in coords])
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2)
                      for _ in range(8)])
    lengths = np.linalg.norm(coords[:, edges[:, :, 0]] - coords[:, edges[:, :, 1]], axis=-1)
    return poses, lengths


def screen(coords, d: float, tau: float = 0.8) -> Iterator[PairResult]:
    """Screen an (N,L,3) array in angstroms using a shared scale d in angstroms.

    Every model must have the same ordered sites. Results are yielded once per
    unordered pair, in index order. Validation occurs when iteration begins.
    A pair is accepted at lower >= tau and rejected at upper < tau.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if (coords.ndim != 3 or coords.shape[-1] != 3 or min(coords.shape[:2]) < 2
            or not np.isfinite(coords).all() or not np.isfinite(d) or d <= 0
            or not 0 <= tau <= 1):
        raise ValueError('need finite (N,L,3) coordinates, N,L >= 2, d > 0 and 0 <= tau <= 1')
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


def screen_files(files: Iterable[Union[str, Path]], *, d: float, tau: float = 0.8,
                 chain: Optional[str] = None) -> Iterator[PairResult]:
    """Read one pool NPZ or ordered single-model PDB/mmCIF files and screen it.

    For structure files, supply the same RNA chain ID for every model.
    The file reader checks that residue names, IDs and order match.
    """
    if isinstance(files, (str, Path)):
        raise ValueError('provide a sequence of paths, e.g. [path]')
    coords = read_pool([Path(path) for path in files], chain)
    return screen(coords, d, tau)
