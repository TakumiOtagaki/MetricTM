import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import metrictm as tm
from metrictm.cli import demo


class Progressive(unittest.TestCase):
    def test_resume(self):
        x, _, y, _ = demo()
        q = tm.PairSearch(x, y, d=1)
        first = q.advance(mode="fast")
        second = q.advance(max_splits=20)
        third = q.advance(max_splits=80)
        self.assertLess(third.upper, first.upper)
        self.assertGreaterEqual(second.lower, first.lower)
        self.assertGreaterEqual(third.lower, second.lower)
        self.assertLessEqual(third.upper, second.upper)
        once = tm.compare(x, y, d=1, max_splits=100)
        self.assertEqual((third.lower, third.upper), (once.lower, once.upper))
        self.assertAlmostEqual(third.lower, tm.score(q.aligned, y, 1))
        self.assertEqual(third.splits, 100)
        self.assertEqual(q.advance(atol=.01).stopped_by, 'gap')

    def test_stopping(self):
        x, _, y, _ = demo()
        search = tm.PairSearch(x, y, d=1)
        r = search.advance(max_seconds=0, tau=.8)
        self.assertEqual((r.decision, r.stopped_by), ('unresolved', 'time'))
        self.assertEqual(search.advance(tau=r.lower).decision, 'accept')
        self.assertEqual(search.advance(tau=r.upper, max_seconds=0).decision, 'unresolved')
        self.assertEqual(search.advance(tau=.8, max_splits=64).decision, 'reject')
        self.assertIsNone(search.advance().decision)

    def test_two_site_optima(self):
        for s in (.1, 1., 2., 4., 10.):
            x = np.array([[0,0,0], [1,0,0]])
            y = x*(1+s)
            r = tm.compare(x,y,d=1,max_splits=50)
            optimum = 1-float(tm.two_point_penalty(s))/2
            self.assertLessEqual(r.lower, optimum+1e-12)
            self.assertGreaterEqual(r.upper, optimum-1e-12)

    def test_pool(self):
        z = demo()
        rows = list(tm.compare_all(z, tau=.8, d=1, max_splits=64))
        self.assertEqual(len(rows), 6)
        for (i,j,r), fast in zip(rows,tm.screen(z,d=1)):
            self.assertEqual((i,j), (fast.i,fast.j))
            self.assertGreaterEqual(r.lower, fast.lower)
            self.assertLessEqual(r.upper, fast.upper+1e-12)
            if fast.decision != 'unresolved':
                self.assertEqual(r.stopped_by, 'screen')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.npz'
            np.savez(path, coords=z)
            rows = list(tm.compare_files([path], molecule='protein'))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r.decision is None for _,_,r in rows))
            self.assertEqual(rows[1][2].lower, tm.compare(z[0],z[2],molecule='protein').lower)

    def test_random_feasible_scores(self):
        rng = np.random.default_rng(4)
        for n in [3,5,12,30]:
            x,y = rng.normal(size=(2,n,3))
            q = tm.PairSearch(x,y)
            r = q.advance(max_splits=48)
            for _ in range(8):
                pose = tm.fit(x,y,rng.random(n))
                d = tm.api._standard_scale(n, 'rna')
                self.assertLessEqual(tm.refine(x,y,d,pose),r.upper+1e-12)

    def test_invalid(self):
        x = demo()[0]
        for kw in [dict(atol=-1),dict(max_seconds=np.nan),dict(max_splits=-1),
                   dict(tau=1.5),dict(molecule='dna')]:
            with self.assertRaises(ValueError):
                tm.compare(x,x,**kw)

    def test_assignment_kept_on_resume(self):
        x,y = np.random.default_rng(12).normal(size=(2,9,3))
        q = tm.PairSearch(x,y)
        r = q.advance(mode="fast",max_splits=2)
        tight = q.advance(mode="fast",assignment=True)
        self.assertLess(tight.upper, r.upper)
        last = q.advance(max_splits=10)
        self.assertLessEqual(last.upper,tight.upper)
        self.assertLessEqual(last.lower,last.upper)

    def test_presets_are_cumulative(self):
        x,y = np.random.default_rng(10).normal(size=(2,12,3))
        q = tm.PairSearch(x,y)
        seq = [q.advance(mode=k) for k in ('fast','standard','thorough')]
        self.assertEqual([s.splits for s in seq], [0,16,256])
        for a,b in zip(seq,seq[1:]):
            self.assertLessEqual(a.lower,b.lower)
            self.assertGreaterEqual(a.upper,b.upper)
        for mode,stage in zip(('standard','thorough'),seq[1:]):
            r = tm.compare(x,y,mode=mode)
            self.assertEqual((r.lower,r.upper), (stage.lower,stage.upper))
        self.assertEqual(tm.compare(x,y).lower,seq[1].lower)
        self.assertEqual(q.advance().splits,256)
        with self.assertRaises(ValueError):
            tm.compare(x,y,mode='slow')
        with self.assertRaises(ValueError):
            list(tm.compare_all([x,y],tau=.9,mode='bad'))

    def assert_motion(self, x, y, result):
        g = result.g
        self.assertAlmostEqual(np.linalg.det(g.rotation), 1.)
        np.testing.assert_allclose(g.rotation.T @ g.rotation, np.eye(3), atol=1e-12)
        aligned = x @ g.rotation.T + g.translation
        np.testing.assert_allclose(g(x), aligned, atol=1e-12)
        self.assertEqual(result.tm_score, result.lower)
        self.assertAlmostEqual(tm.score(aligned, y, 1.), result.lower, places=14)

    def test_motion_direction(self):
        x = np.vstack([np.eye(3), np.zeros(3)])
        y = x[:, [2, 0, 1]] + [7., -2., 9.]
        result = tm.compare(x, y, d=1, max_seconds=0)
        self.assert_motion(x, y, result)
        np.testing.assert_allclose(result.g(x), y, atol=1e-12)
        np.testing.assert_allclose(result.g(x[0]), y[0], atol=1e-12)
        with self.assertRaises(ValueError):
            result.g.rotation[0,0] = 0

    def test_motion_snapshot(self):
        x, y = np.random.default_rng(7).normal(size=(2, 12, 3))
        search = tm.PairSearch(x, y, d=1)
        initial = search.advance(max_seconds=0)
        saved = initial.g(x)
        for mode in ('fast', 'standard', 'thorough'):
            result = search.advance(mode=mode)
            self.assert_motion(x, y, result)
            np.testing.assert_array_equal(result.g(x), search.aligned)
        self.assertGreater(result.lower, initial.lower)
        np.testing.assert_array_equal(initial.g(x), saved)
        self.assert_motion(x, y, initial)

    def test_motion_for_screened_and_refined_pairs(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(10, 3))
        z = np.stack([x, x[:, [1, 2, 0]] + 4, x + rng.normal(scale=.05, size=x.shape),
                      x*10, rng.normal(size=x.shape)])
        self.assertTrue(any(r.reason.startswith('center_') for r in tm.screen(z, d=1)))
        for tau in (None, .8, .4):
            for i, j, result in tm.compare_all(z, tau=tau, d=1):
                self.assert_motion(z[i], z[j], result)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.npz'
            np.savez(path, coords=z)
            for i, j, result in tm.compare_files([path], tau=.8, d=1):
                self.assert_motion(z[i], z[j], result)
