from importlib.util import find_spec
import unittest

from metrictm import decide_exact


@unittest.skipUnless(find_spec('z3') and find_spec('sympy'), 'install the exact extra')
class Exact(unittest.TestCase):
    x = [[0,0,0],[1,0,0]]
    y = [[0,0,0],[2,0,0]]

    def test_exact_threshold(self):
        for backend in ('cad', 'nlsat'):
            for tau,decision in [(.8,'accept'),('0.800000000000000001','reject'),
                                 ('799999999999999999/1000000000000000000','accept')]:
                with self.subTest(backend=backend, tau=tau):
                    r = decide_exact(self.x,self.y,d=1,tau=tau,backend=backend,max_seconds=15)
                    self.assertEqual(r.decision,decision)

    def test_algebraic_lengths(self):
        from metrictm._exact_worker import solve
        x,y = [['0','0','0'],['1','0','0']], [['0','0','0'],['1','1','0']]
        for backend in ('cad','nlsat'):
            for t,answer in [('4/5','accept'),('1','reject')]:
                self.assertEqual(solve(x,y,t,'rna','1',backend),answer)

    def test_projection_and_lifting(self):
        import sympy as sp
        from metrictm._cad import feasible
        x,y = sp.symbols('x y')
        # Degree drops when x=0. Also check identically zero fibers,
        # shared roots and a tangency where only a point is feasible.
        self.assertTrue(feasible([x,y], [(x,'='),(x*y,'='),(y-1,'>')]))
        self.assertFalse(feasible([x,y], [(x,'='),(x*y-1,'=')]))
        self.assertFalse(feasible([x,y], [(x*y+1,'='),(x*y-1,'=')]))
        self.assertTrue(feasible([x,y], [(1-x*x-y*y,'>='),(x-1,'>=')]))
        self.assertFalse(feasible([x,y], [(1-x*x-y*y,'>='),(x-1,'>')]))
        self.assertTrue(feasible([x,y], [(x*x-2,'='),(y*y-x,'='),(y,'>')]))

    def test_timeout_and_bad_input(self):
        r = decide_exact(self.x,self.y,tau=.8,max_seconds=0)
        self.assertEqual((r.decision,r.reason),('unresolved','timeout'))
        for options in [dict(d=0),dict(backend='unknown'),dict(max_seconds=-1)]:
            with self.assertRaises(ValueError):
                decide_exact(self.x,self.y,tau=.8,**options)

    def test_rigid_motion(self):
        # A nontrivial exact proper rotation and a translation.
        x = self.x+[[0,1,0]]
        y = [[1,2,3],[1,3,3],[0,2,3]]
        for backend in ('cad','nlsat'):
            self.assertEqual(decide_exact(x,y,tau=1,backend=backend,max_seconds=10).decision,'accept')
            # Only a reflection can match this tetrahedron.
            a, b = x+[[0,0,1]], x+[[0,0,-1]]
            self.assertEqual(decide_exact(a,b,tau=1,backend=backend,max_seconds=10).decision,'reject')

    def test_two_segment_sweep(self):
        from metrictm._exact_worker import solve
        from metrictm import two_point_penalty
        x = [['0','0','0'],['1','0','0']]
        for length in ['0','1','1.5','2.1','2.2','3','7']:
            y = [['0','0','0'],[length,'0','0']]
            best = 1-float(two_point_penalty(abs(float(length)-1)))/2
            for tau in ['0.51','0.74','0.81','0.94','1']:
                answer = 'accept' if best>=float(tau) else 'reject'
                for backend in ('cad','nlsat'):
                    self.assertEqual(solve(x,y,tau,'rna','1',backend),answer)
