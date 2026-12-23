"""A one-sided numerical diagnostic for a supplied rigid motion."""
from dataclasses import dataclass

import numpy as np

from .api import _standard_scale
from .core import _weighted_motion, coordinates, squared_scaled


@dataclass(frozen=True, eq=False)
class OptimalityCheck:
    status: str
    score: float
    updated_score: float
    tangent_gain: float
    updated_rotation: np.ndarray
    updated_translation: np.ndarray

    @property
    def gain(self):
        return self.updated_score - self.score

    def __bool__(self):
        raise TypeError('inspect .status explicitly; inconclusive does not imply optimality')


def check_optimality(x, y, rotation=None, translation=None, *,
                     molecule='rna', d=None, atol=1e-10):
    """Check g(x)=R x+t, using X @ R.T + t for (L,3) arrays.

    Omit R and t for already superposed coordinates. One Kabsch update
    with weights q_i(g)^2 tests a necessary condition for global optimality.
    Only a measured score gain above atol yields 'not_optimal'. A tie or
    a small change yields 'inconclusive'. This is a float64 diagnostic.
    """
    x, y = coordinates(x), coordinates(y)
    if x.shape != y.shape:
        raise ValueError('fixed correspondence requires equal lengths')
    if molecule not in ('rna', 'protein'):
        raise ValueError('expected rna or protein')
    if d is None:
        d = _standard_scale(len(x), molecule)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError('atol must be finite and nonnegative')
    r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    t = np.zeros(3) if translation is None else np.asarray(translation, dtype=float)
    if (r.shape != (3,3) or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-10, rtol=0)
            or np.linalg.det(r) <= 0):
        raise ValueError('rotation must be a proper orthogonal (3,3) matrix')
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError('translation must have shape (3,) and finite values')
    z = squared_scaled(x @ r.T + t, y, d)
    q = 1/(1+z)
    w = q*q
    if not np.isfinite(z).all() or not w.any():
        raise ArithmeticError('residuals outside supported numeric range')
    cx, row_rotation, cy = _weighted_motion(x, y, w)
    shift = cy - cx @ row_rotation
    updated_z = squared_scaled(x @ row_rotation + shift, y, d)
    before = float(q.mean())
    after = float(np.mean(1/(1+updated_z)))
    tangent_gain = float(np.mean(w*(z-updated_z)))
    if not np.isfinite(tangent_gain):
        raise ArithmeticError('nonfinite weighted improvement')
    status = 'not_optimal' if after-before > atol else 'inconclusive'
    return OptimalityCheck(status, before, after, tangent_gain, row_rotation.T, shift)
