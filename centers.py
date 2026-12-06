from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import nextafter, sqrt


def reaches_cutoff(x, y, cutoff):
    """x,y are exact rational spoke losses. Test sqrt(x)+sqrt(y) <= sqrt(1-cutoff)."""
    slack = 1-cutoff-x-y
    return slack >= 0 and slack**2 >= 4*x*y


def center_pair_bounds(scores, tau):
    """Map unordered member pairs to (lower bound, center) via two close spokes.

    scores maps sorted, distinct model indices to feasible score lower bounds
    within one fixed-correspondence, common-scale ensemble. Only original
    spokes are used. A pair may be inferred even if absent from scores.
    """

    if not 0 <= tau <= 1:
        raise ValueError("expected a score cutoff in [0, 1]")
    cutoff = Fraction(str(tau))
    neighbors = defaultdict(list)
    for (i, j), score in scores.items():
        if not i < j or not 0 <= score <= 1:
            raise ValueError("expected ordered indices and a feasible score in [0, 1]")
        spoke = Fraction(str(score))
        if spoke >= cutoff:
            neighbors[i].append((j, 1-spoke))
            neighbors[j].append((i, 1-spoke))
    inferred = {}
    for center in sorted(neighbors):
        for (i, x), (j, y) in combinations(sorted(neighbors[center]), 2):
            if not reaches_cutoff(x, y, cutoff):
                continue
            # Evaluate 1-x-y exactly before the single radical; guard rounding
            # against the same decimal-score convention used for input.
            lower = max(tau, float(1-x-y) - 2*sqrt(float(x*y)))
            if not reaches_cutoff(x, y, Fraction(str(lower))):
                lower = max(tau, nextafter(lower, 0.0))
                if not reaches_cutoff(x, y, Fraction(str(lower))):
                    lower = tau
            if (i, j) not in inferred or lower > inferred[i, j][0]:
                inferred[i, j] = lower, center
    return inferred
