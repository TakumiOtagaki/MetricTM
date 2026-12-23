"""Opt-in threshold decisions. Always start from the original input numbers."""
from dataclasses import dataclass
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
import json
import math
import subprocess
import sys
from time import perf_counter


@dataclass(frozen=True)
class ExactDecision:
    decision: str
    backend: str
    seconds: float
    reason: str


def _number(v):
    # A Python float 0.8 is interpreted as the decimal written by str, not
    # the slightly larger rational represented by its binary expansion.
    return Fraction(str(v))


def decide_exact(x, y, *, tau, molecule='rna', d=None, backend='nlsat', max_seconds=5):
    """Decide whether the optimum reaches tau, including equality.

    Values are interpreted via str. Use strings for exact decimal input.
    Time includes solver setup in an isolated worker. None disables timeout.
    """
    start = perf_counter()
    if backend not in ('nlsat', 'cad'):
        raise ValueError('expected nlsat or cad')
    if molecule not in ('rna','protein'):
        raise ValueError('expected rna or protein')
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds < 0):
        raise ValueError('expected nonnegative finite seconds or None')
    x, y = [[[str(_number(a)) for a in row] for row in trace] for trace in (x,y)]
    if not x or len(x) != len(y) or any(len(row)!=3 for row in x+y):
        raise ValueError('two equally long, nonempty 3D traces required')
    if not 0 <= _number(tau) <= 1 or (d is not None and _number(d) <= 0):
        raise ValueError('expected tau in [0,1] and positive scale')
    if find_spec('z3') is None or (backend == 'cad' and find_spec('sympy') is None):
        raise ImportError('install metrictm[exact] to use decide_exact')
    request = [x, y, str(_number(tau)), molecule, None if d is None else str(_number(d)), backend]
    try:
        worker = subprocess.run([sys.executable, '-m', 'metrictm._exact_worker'],
                                cwd=Path(__file__).resolve().parents[1],
                                input=json.dumps(request), text=True, capture_output=True,
                                timeout=max_seconds, check=True)
    except subprocess.TimeoutExpired:
        return ExactDecision('unresolved', backend, perf_counter()-start, 'timeout')
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'exact worker failed ({exc.returncode}): {exc.stderr[-800:]}') from exc
    verdict = worker.stdout.strip()
    if verdict not in ('accept','reject','unresolved'):
        raise RuntimeError('unexpected exact worker output')
    return ExactDecision(verdict, backend, perf_counter()-start,
                         'unknown' if verdict == 'unresolved' else 'decided')
