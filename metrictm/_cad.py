"""Reference sign-invariant CAD. Slow by design, intended for tiny checks."""
from itertools import combinations

import sympy as sp
from z3.z3num import RealVar, Numeral, eval_sign_at, isolate_roots


def _rank_polys(f, g, x):
    # The nullity of the Sylvester matrix is the gcd degree. Over the reals
    # S and S.T*S have the same nullity. The trailing zero coefficients
    # of the latter's characteristic polynomial count its zero eigenvalues.
    m, n = f.degree(), g.degree()
    if min(m, n) <= 0:
        return
    rows = []
    for poly, shifts in [(f,n), (g,m)]:
        for i in range(shifts):
            rows.append([0]*i + poly.all_coeffs() + [0]*(shifts-i-1))
    s = sp.Matrix(rows)
    yield from (s.T*s).charpoly().all_coeffs()[1:]


def _project(polys, x):
    # Include all possible degree drops. On each connected base cell,
    # degrees and gcd degrees (with derivatives and between pairs) are
    # constant. Thus distinct roots cannot collide or change their order.
    # Identically zero specializations impose no cuts.
    active = []
    for p in polys:
        f = sp.Poly(p,x)
        yield from f.all_coeffs()
        tails = []
        while f.degree() > 0:
            tails.append(f)
            yield from _rank_polys(f, f.diff(), x)
            f = f - sp.Poly(f.LC()*x**f.degree(), x)
        active.append(tails)
    for left, right in combinations(active,2):
        for f in left:
            for g in right:
                yield from _rank_polys(f, g, x)


def _expr(p, xs):
    # Clear positive integer denominators before exact root isolation.
    poly = sp.Poly(p, *xs, domain=sp.QQ).clear_denoms()[1]
    from z3 import RealVal
    terms = []
    for powers, coefficient in poly.terms():
        term = RealVal(int(coefficient))
        for j,k in enumerate(powers):
            if k:
                term *= RealVar(j)**k
        terms.append(term)
    return sum(terms)


def _samples(layer, point):
    roots = []
    for p, coeffs in layer:
        if not coeffs or any(eval_sign_at(c, point[:m]) for c,m in coeffs):
            roots.extend(isolate_roots(p, point))
    roots.sort()
    if not roots:
        yield Numeral(0)
        return
    prev = roots[0]
    yield prev-1
    yield prev
    for root in roots[1:]:
        if root != prev:
            yield (prev+root)/2
            yield root
            prev = root
    yield prev+1


def feasible(xs, constraints):
    """Test the conjunction by lifting over points AND intervening intervals."""
    stack = [[] for _ in xs]
    checks = [[] for _ in xs]
    pending = set()
    for p,sign in constraints:
        p = sp.sympify(p)
        k = max((xs.index(v) for v in p.free_symbols), default=-1)
        if k < 0:
            if not {'=': p==0, '>':p>0, '>=':p>=0}[sign]:
                return False
            continue
        checks[k].append((_expr(p, xs[:k+1]),sign))
        pending.add(p)
    for k in reversed(range(len(xs))):
        x = xs[k]
        cuts = set()
        # It suffices to decompose by the distinct nonconstant factors.
        for p in pending:
            cuts.update(f for f,_ in sp.factor_list(p)[1])
        for p in cuts:
            if x in p.free_symbols:
                coeffs = []
                for c in sp.Poly(p,x).all_coeffs():
                    if not c:
                        continue
                    if not c.free_symbols:
                        coeffs = []  # at least one fixed nonzero coefficient
                        break
                    m = 1+max(xs.index(v) for v in c.free_symbols)
                    coeffs.append((_expr(c, xs[:m]), m))
                stack[k].append((_expr(p,xs[:k+1]), coeffs))
        if k:
            pending = {p for p in _project(cuts,x) if p.free_symbols}

    def visit(point):
        k = len(point)
        if k == len(xs):
            return True
        for t in _samples(stack[k],point):
            child = point+[t]
            for p,sign in checks[k]:
                v = eval_sign_at(p,child)
                if not {'=':v==0, '>':v>0, '>=':v>=0}[sign]:
                    break
            else:
                if visit(child):
                    return True
        return False
    return visit([])
