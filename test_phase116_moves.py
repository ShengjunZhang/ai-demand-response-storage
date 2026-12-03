import unittest

import numpy as np

from transition_assets.phase109_sizing import Problem, size
from transition_assets.phase116_moves import active_windows, apply_moves, propose


def fixture(which):
    if which == 'ordering':
        return (Problem([(0, 4, 1., 1.)], np.array([1., 1., 0., 0.]),
                        np.ones(4), np.ones(4), 1., [0], .5, eta=1.), [0, 1, 0, 0])
    if which == 'priority':
        return (Problem([(1, 3, 1., 1.)], np.array([0., 0., 1., 0.]),
                        np.ones(4), np.ones(4), 1., [1], .5, eta=1.), [0, 1])
    if which == 'tied':
        return (Problem([(2, 4, 1., 1.)], np.array([0., 0., 1., 0., 0., 2., 0., 0.]),
                        np.ones(8), np.ones(8), 1., [2], .5, eta=1.), [1, 0])
    raise ValueError(which)


class TaskMoves(unittest.TestCase):
    def test_ordering_saves_at_fixed_call_work(self):
        p, q = fixture('ordering')
        r = propose(p, q, True)
        self.assertEqual(r['status'], 'move')
        self.assertAlmostEqual(r['before'], 2)
        self.assertAlmostEqual(r['after'], 0, places=5)
        self.assertAlmostEqual(r['call_change'], 0, places=6)
        self.assertTrue(r['moves'])

    def test_priority_needs_more_call_work(self):
        p, q = fixture('priority')
        self.assertEqual(propose(p, q, True)['status'], 'no_move')
        r = propose(p, q, False)
        self.assertEqual(r['status'], 'move')
        self.assertGreater(r['call_change'], 0)
        self.assertAlmostEqual(size(p, [0, *apply_moves(p, q, r['moves']), 0])['energy'],
                               r['after'], places=6)
        self.assertGreater(r['before'] - r['after'], .49)

    def test_relief_at_one_tied_window_does_not_save_energy(self):
        p, q = fixture('tied')
        u = np.array([0., 0., 1., 0., 0., 0., 0., 0.])
        energy, wins = active_windows(p, u)
        self.assertEqual(energy, 1)
        self.assertTrue({(2, 3, 1.), (5, 6, 1.)}.issubset(wins))
        shifted = u.copy()
        shifted[2:4] = [0, 1]
        self.assertAlmostEqual(size(p, shifted)['energy'], energy)
        self.assertEqual(propose(p, q, False)['status'], 'no_move')

    def test_illegal_ledger_is_rejected(self):
        p, q = fixture('priority')
        with self.assertRaises(ValueError):
            apply_moves(p, q, [[0, 2, 0, .5]])
        with self.assertRaises(ValueError):
            apply_moves(p, q, [[0, 2, 1, -.5]])

    def test_all_three_fixtures_against_independent_physical_solves(self):
        from scripts.run_phase116_moves import check_fixed
        from transition_assets.phase112_priority import compare_priority
        expected = {'ordering': (2.,0.,0.), 'priority': (1.,1.,.5), 'tied': (1.,1.,1.)}
        for name,(baseline,cap_opt,joint_opt) in expected.items():
            with self.subTest(name=name):
                p,q = fixture(name)
                decisions = [propose(p,q,keep) for keep in (True,False)]
                e0,w0,_ = check_fixed(p,q,[])
                self.assertAlmostEqual(e0,baseline,places=5)
                for keep,r in zip((True,False),decisions):
                    e,w,residual = check_fixed(p,q,r['moves'])
                    self.assertLess(residual,2e-5)
                    self.assertAlmostEqual(e,r['after'],places=5)
                    self.assertAlmostEqual(w-w0,r['call_change'],places=5)
                    if keep:
                        self.assertLessEqual(w,w0+2e-5)
                oracle = compare_priority(p)
                self.assertAlmostEqual(oracle['priority']['objective_value'],cap_opt,places=5)
                self.assertAlmostEqual(oracle['joint']['objective_value'],joint_opt,places=5)
