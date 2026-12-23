"""Progressive float64 bounds for two traces with fixed correspondence."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations, count
from math import isfinite
from operator import index
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np

from .api import _standard_scale, screen
from .core import (coordinates, fit, matching_features, matching_upper, score,
                   squared_scaled, two_point_penalty)
from .structure_input import read_pool


@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float
    decision: Optional[str]
    stopped_by: str
    splits: int
    seconds: float

    @property
    def gap(self):
        return self.upper - self.lower


# Extra starts, dense assignment, cumulative split target.
_MODES = {'fast': (0, False, 0), 'standard': (4, True, 16),
          'thorough': (4, True, 256)}


def _decision(b, u, tau):
    if tau is None:
        return None
    return 'accept' if b >= tau else 'reject' if u < tau else 'unresolved'


def _check(tau, atol, max_seconds, max_splits, mode):
    if mode not in _MODES:
        raise ValueError("mode must be fast, standard or thorough")
    for name, value in [('tau', tau), ('atol', atol)]:
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f'{name} must be in [0,1]')
    if max_seconds is not None and (not isfinite(max_seconds) or max_seconds < 0):
        raise ValueError('max_seconds must be finite and nonnegative')
    if max_splits is not None and index(max_splits) < 0:
        raise ValueError('max_splits must be nonnegative')


class PairSearch:
    """Keep the best superposition and a frontier of unexamined score intervals.

    Each advance adds work. The initial Kabsch fit and matching bounds are
    always computed. Time is a soft budget, checked between updates and splits.
    """

    def __init__(self, x, y, *, molecule='rna', d=None):
        start = perf_counter()
        self._x, self._y = x, y = coordinates(x).copy(), coordinates(y).copy()
        if x.shape != y.shape or len(x) < 2:
            raise ValueError('need two equal-length (L,3) traces with L >= 2')
        if molecule not in ('rna', 'protein'):
            raise ValueError('expected rna or protein')
        self._d = _standard_scale(len(x), molecule) if d is None else float(d)
        if not isfinite(self._d) or self._d <= 0:
            raise ValueError('expected a finite positive scale')
        self._best = fit(x, y)
        self._b = float(score(self._best, y, self._d))
        rng = np.random.default_rng(20261206)
        n = len(x)
        edges = np.stack([rng.permutation(n)[:2*(n//2)].reshape(-1, 2) for _ in range(8)])
        self._u = float(matching_upper(matching_features(x, edges),
                                       matching_features(y, edges), n, self._d))
        self._serial = count()
        self._queue = [(-self._u, next(self._serial), np.zeros(n), np.ones(n))]
        self._splits = 0
        self._assigned = False
        self._rk_left = 10
        self._current = self._best
        self._starts = 0
        self._seconds = perf_counter() - start

    @property
    def aligned(self):
        """Coordinates of X in the frame of Y attaining the current lower bound."""
        return self._best.copy()

    def _consider(self, pose):
        old = self._b
        value = float(score(pose, self._y, self._d))
        if value > old:
            self._b, self._best = value, pose
        return self._b - old

    def _start_window(self):
        n = len(self._x)
        width = n//2
        left = (n-width)*self._starts//3
        self._starts += 1
        w = np.zeros(n)
        w[left:left+width] = 1
        self._current = fit(self._x, self._y, w)
        self._consider(self._current)
        self._rk_left = 10

    def _update(self):
        # A new start can initially score less than the incumbent.
        w = (1+squared_scaled(self._current, self._y, self._d))**-2
        prev = score(self._current, self._y, self._d)
        self._current = fit(self._x, self._y, w)
        self._consider(self._current)
        gain = score(self._current, self._y, self._d) - prev
        self._rk_left = self._rk_left-1 if gain > 1e-10 else 0

    def _assignment(self):
        try:
            from scipy.optimize import linear_sum_assignment
            from scipy.spatial.distance import pdist, squareform
        except ImportError as exc:
            raise ImportError('assignment=True requires scipy>=1.9.3') from exc
        costs = squareform(two_point_penalty(abs(pdist(self._x)-pdist(self._y))/self._d))
        rows, cols = linear_sum_assignment(costs, maximize=True)
        self._u = min(self._u, 1-float(costs[rows,cols].mean())/2)
        self._assigned = True

    def _child(self, a, b):
        # (q-a)(q-b) <= 0 and 1/q=1+z imply q <= a+b-ab(1+z).
        # Minimize sum(ab*z) over ALL motions. The minimizer is feasible
        # for the original problem even when it violates this child's box.
        w = a*b
        upper = float(b.mean())
        if w.any():
            pose = fit(self._x, self._y, w)
            gain = self._consider(pose)
            if gain > 1e-10:
                self._rk_left = 10
                self._current = pose
            z = squared_scaled(pose, self._y, self._d)
            upper = min(upper, float(np.mean(a+b-w*(1+z))))
        upper = min(self._u, upper)
        if upper > self._b:
            heappush(self._queue, (-upper, next(self._serial), a, b))

    def _split(self):
        _, _, a, b = heappop(self._queue)
        # Split widest first. Among ties, try poorly superposed residues first.
        if not self._splits:
            self._order = np.argsort(-squared_scaled(self._best, self._y, self._d))
        k = self._order[np.argmax((b-a)[self._order])]
        mid = (a[k]+b[k])/2
        left, right = b.copy(), a.copy()
        left[k] = right[k] = mid
        self._child(a, left)
        self._child(right, b)
        self._splits += 1
        self._u = min(self._u, max(self._b, -self._queue[0][0])) if self._queue else self._b

    def advance(self, *, tau=None, atol=None, max_seconds=None, max_splits=None, assignment=None, mode="standard"):
        """Stop at the first satisfied goal or budget. Counts and time are cumulative."""
        _check(tau, atol, max_seconds, max_splits, mode)
        start = perf_counter()
        starts, dense, target = _MODES[mode]
        if assignment is None:
            assignment = dense
        limit = target if max_splits is None else self._splits + max_splits
        while True:
            if not (0 <= self._b <= self._u + 1e-10 and self._u <= 1):
                raise ArithmeticError('inconsistent numerical bounds')
            self._u = max(self._u, self._b)
            decision = _decision(self._b, self._u, tau)
            if decision in ('accept', 'reject'):
                reason = 'threshold'
            elif self._u-self._b <= (atol or 0):
                reason = 'gap'
            elif max_seconds is not None and perf_counter()-start >= max_seconds:
                reason = 'time'
            elif self._rk_left:
                self._update()
                continue
            elif self._starts < starts:
                self._start_window()
                continue
            elif assignment and not self._assigned:
                self._assignment()
                continue
            elif self._splits < limit:
                self._split()
                continue
            else:
                reason = 'split_limit'
            self._seconds += perf_counter()-start
            return Bounds(self._b, self._u, decision, reason, self._splits, self._seconds)


def compare(x, y, *, molecule='rna', d=None, tau=None, atol=None,
            max_seconds=None, max_splits=None, assignment=None, mode="standard"):
    """Return one interval, with optional threshold and accuracy goals."""
    return PairSearch(x, y, molecule=molecule, d=d).advance(
        tau=tau, atol=atol, max_seconds=max_seconds, max_splits=max_splits,
        assignment=assignment, mode=mode)


def compare_all(coords, *, molecule='rna', d=None, tau=None, atol=None,
                max_seconds=None, max_splits=None, assignment=None, mode="standard"):
    """Yield (i,j,Bounds) with per-pair budgets. Screen first for threshold queries."""
    _check(tau, atol, max_seconds, max_splits, mode)
    options = dict(atol=atol, max_seconds=max_seconds, max_splits=max_splits, assignment=assignment, mode=mode)
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 3 or len(coords) < 2:
        raise ValueError('expected a pool of at least two traces')
    if tau is None:
        for i,j in combinations(range(len(coords)), 2):
            yield i, j, compare(coords[i], coords[j], molecule=molecule, d=d, **options)
        return
    for r in screen(coords, molecule=molecule, d=d, tau=tau):
        if r.decision != 'unresolved':
            yield r.i, r.j, Bounds(r.lower, r.upper, r.decision, 'screen', 0, 0.)
            continue
        pair = compare(coords[r.i], coords[r.j], molecule=molecule, d=d, tau=tau, **options)
        b,u = max(r.lower, pair.lower), min(r.upper, pair.upper)
        if b > u + 1e-10:
            raise ArithmeticError('inconsistent pool bounds')
        yield r.i, r.j, Bounds(b, max(b,u), pair.decision, pair.stopped_by, pair.splits, pair.seconds)


def compare_files(files, *, chain=None, molecule=None, **options):
    """Like compare_all, with the same structure checks as screen_files."""
    if isinstance(files, (str, Path)):
        raise ValueError('provide a sequence of paths')
    coords, detected = read_pool([Path(f) for f in files], chain)
    if detected and molecule is not None and detected != molecule:
        raise ValueError('molecule does not match selected chain')
    return compare_all(coords, molecule=detected or ('rna' if molecule is None else molecule), **options)
