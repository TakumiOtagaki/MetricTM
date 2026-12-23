import unittest
import numpy as np
import metrictm as tm


class Optimality(unittest.TestCase):
    x = np.vstack([np.eye(3), np.zeros(3)])
    r = np.array([[0,-1,0],[1,0,0],[0,0,1]])
    t = np.array([2,3,4])
    y = x @ r.T + t

    def test_witness_and_exact_match(self):
        a = tm.check_optimality(self.x,self.y)
        self.assertEqual(a.status,'not_optimal')
        np.testing.assert_allclose(self.x @ a.updated_rotation.T + a.updated_translation,self.y)
        b = tm.check_optimality(self.x,self.y,self.r,self.t)
        self.assertEqual(b.score,1)
        self.assertEqual(b.status,'inconclusive')
        with self.assertRaises(TypeError):
            bool(b)

    def test_fixed_point_can_be_suboptimal(self):
        x = np.array([[-1,0,0],[1,0,0]])
        a = tm.check_optimality(x,2*x,d=1)
        self.assertEqual(a.status,'inconclusive')
        self.assertAlmostEqual(a.score,.5)
        self.assertAlmostEqual(tm.score(x+[1,0,0],2*x,1),.6)

    def test_nonunique_rotation(self):
        x = np.array([[0,0,-1],[0,0,1]])
        self.assertEqual(tm.check_optimality(x,x,self.r).status,'inconclusive')

    def test_random_gains(self):
        rng = np.random.default_rng(22)
        for _ in range(24):
            x,y = rng.normal(size=(2,40,3))
            a = tm.check_optimality(x,y,self.r,self.t,molecule='protein')
            self.assertGreaterEqual(a.tangent_gain,-1e-12)
            self.assertGreaterEqual(a.gain+1e-12,a.tangent_gain)
            self.assertAlmostEqual(a.updated_score,tm.score(
                x @ a.updated_rotation.T + a.updated_translation,y,tm.api._standard_scale(40,'protein')))
            b = tm.check_optimality(x,y,self.r,self.t,molecule='protein',atol=1)
            self.assertEqual(b.status,'inconclusive')

    def test_bad_inputs(self):
        for kw in [dict(rotation=-np.eye(3)),dict(rotation=2*self.r),dict(translation=[1,2]),
                   dict(d=0),dict(atol=-1),dict(molecule='dna')]:
            with self.assertRaises(ValueError):
                tm.check_optimality(self.x,self.y,**kw)
