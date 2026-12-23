"""Isolated exact real arithmetic for a fixed correspondence."""
from fractions import Fraction
import json
from math import isqrt
import sys


def solve(x, y, tau, molecule, d, backend):
    if len(x) == 1 or Fraction(tau) == 0:
        return 'accept'
    if backend == 'cad':
        import sympy as sp
        from ._cad import feasible
        number = sp.Rational
        var = sp.Symbol
    else:
        import z3
        number = z3.RealVal
        var = z3.Real
    # Constraints are polynomials with prescribed signs.
    polys = []
    variables = []

    def new(name):
        v = var(name)
        variables.append(v)
        return v

    n = len(x)
    cutoff = number(tau)
    if d is not None:
        scale = number(d)
    elif molecule == 'rna' and n <= 29:
        scale = number(next(t for end,t in ((11,3),(15,4),(19,5),(23,6),(29,7)) if n<=end))/10
    elif molecule == 'protein' and n <= 21:
        scale = number('1/2')
    else:
        scale = new('scale')
        polys.append((scale, '>'))
        if molecule == 'rna':
            polys.append((50*(scale+number('5/2'))**2 - 9*(2*n-1), '='))
        else:
            polys.append(((25*scale+45)**3 - 31**3*(n-15), '='))

    if n == 2:
        # Align both segments on a line. Any split of the absolute length
        # discrepancy is feasible. Exchanging the two lengths only negates t.
        lengths = []
        for trace, name in ((x,'length_x'), (y,'length_y')):
            square = sum((Fraction(a)-Fraction(b))**2 for a,b in zip(*trace))
            root = Fraction(isqrt(square.numerator),isqrt(square.denominator))
            if root*root == square:
                length = number(str(root))
            else:
                length = new(name)
                polys.extend([(length,'>'), (length**2-number(str(square)), '=')])
            lengths.append(length)
        t = new('t')
        distances = [t**2, (lengths[0]-lengths[1]-t)**2]
    else:
        a,b,c,w = [new(k) for k in 'abcw']
        polys.append((a*a+b*b+c*c+w*w-1,'='))
        rotation = ((1-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w)),
                    (2*(a*b+c*w), 1-2*(a*a+c*c), 2*(b*c-a*w)),
                    (2*(a*c-b*w), 2*(b*c+a*w), 1-2*(a*a+b*b)))
        perfect = Fraction(tau) == 1
        distances = []
        if perfect:
            # Every residual must vanish. Remove translation by subtracting
            # the first match. For vectors u,v and a unit quaternion p,
            # R(p)u=v iff p*(0,u)=(0,v)*p, four linear constraints on p.
            first = len(polys)
            for left, right in zip(x[1:],y[1:]):
                u = [number(v)-number(t) for v,t in zip(left,x[0])]
                v = [number(r)-number(t) for r,t in zip(right,y[0])]
                diff = [s-t for s,t in zip(u,v)]
                h,j,k = [s+t for s,t in zip(u,v)]
                cross = [b*k-c*j, c*h-a*k, a*j-b*h]
                polys.append((sum(r*t for r,t in zip((a,b,c),diff)), '='))
                polys.extend((w*t+r, '=') for t,r in zip(diff,cross))
            if backend == 'cad':
                # Eliminate the linear equations first. Only the unit norm
                # on the rational null space remains to be tested.
                A, _ = sp.linear_eq_to_matrix([p for p,_ in polys[first:]], (a,b,c,w))
                basis = A.nullspace()
                if not basis:
                    return 'reject'
                # Any nonzero null vector can be normalized. Restrict to its line.
                t = sp.Symbol('s')
                return 'accept' if feasible([t], [(basis[0].dot(basis[0])*t**2-1,'=')]) else 'reject'
        else:
            translation = [new('t'+k) for k in 'xyz']
            for left,right in zip(x,y):
                residual = [sum(r*number(u) for r,u in zip(row,left))+shift-number(v)
                            for row,shift,v in zip(rotation,translation,right)]
                distances.append(sum(z*z for z in residual))

    d2 = scale*scale
    if not distances:
        pass  # Perfect superposition already encoded above.
    elif backend == 'cad' or n == 2:
        # Accumulate numerator/denominator of the sum without adding variables.
        top, bottom = 0, 1
        for z in distances:
            top, bottom = top*(d2+z)+d2*bottom, bottom*(d2+z)
        polys.append((top-n*cutoff*bottom, '>='))
    else:
        scores = []
        for i,z in enumerate(distances):
            q = new(f'q{i}')
            polys.extend([(q*(d2+z)-d2,'='), (q,'>'), (1-q,'>=')])
            scores.append(q)
        polys.append((sum(scores)-n*cutoff,'>='))
    if backend == 'cad':
        return 'accept' if feasible(variables, polys) else 'reject'
    solver = z3.Tactic('qfnra-nlsat').solver()
    for p, sign in polys:
        solver.add(p==0 if sign=='=' else p>0 if sign=='>' else p>=0)
    result = solver.check()
    return 'accept' if result == z3.sat else 'reject' if result == z3.unsat else 'unresolved'


if __name__ == '__main__':
    print(solve(*json.load(sys.stdin)))
