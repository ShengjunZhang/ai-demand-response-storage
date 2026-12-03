import copy
import unittest

import numpy as np

from transition_assets.phase109_sizing import Problem
from transition_assets.phase113_timing import shift_calls, solve_case, case_metrics, audit_case
from tests.test_phase112_priority import conflict


class TimingTests(unittest.TestCase):
    def test_two_calls_and_gap(self):
        p = Problem([], np.ones(192), np.ones(192), np.ones(192)*2,
                    1., [72, 73, 80, 81], .1)
        for start in [48, 72, 96]:
            for gap in [2, 6, 24]:
                q = shift_calls(p, start, gap)
                self.assertEqual(q.events, [start, start+1, start+2+gap, start+3+gap])

    def test_only_events_change(self):
        p = Problem([(0, 4, 1., 1.)], np.ones(192), np.ones(192),
                    np.ones(192)*2, .5, [72, 73, 80, 81], .1)
        before = copy.deepcopy(p)
        q = shift_calls(p, 48, 6)
        for key in vars(p):
            if key != 'events':
                np.testing.assert_equal(getattr(q, key), getattr(before, key))
            np.testing.assert_equal(getattr(p, key), getattr(before, key))
        np.testing.assert_array_equal(p.reference(), q.reference())

    def test_reject_invalid_indices(self):
        p = Problem([], np.ones(192), np.ones(192), np.ones(192), 1., [0], 0.)
        for start, gap in [(-1, 2), (190, 2), (1.5, 2), (1, -1), (1, 2.5)]:
            with self.assertRaises(ValueError):
                shift_calls(p, start, gap)

    def test_time_shift_can_change_feasibility(self):
        fixed = np.r_[np.ones(4), np.zeros(4), np.ones(4)]
        p = Problem([], fixed, np.ones(12), np.ones(12)*2, 1., [0], .5, eta=1.)
        a = solve_case(shift_calls(p, 0, 0))
        b = solve_case(shift_calls(p, 4, 0))
        self.assertEqual(a['stages']['joint']['status'], 'optimal')
        self.assertEqual(b['stages']['joint']['status'], 'infeasible')
        self.assertEqual(case_metrics(shift_calls(p, 4, 0), b)['classification'], 'infeasible')
        self.assertLess(audit_case(shift_calls(p, 0, 0), a)['max_error'], 2e-5)

    def test_priority_gap_certified(self):
        p = conflict()
        r = solve_case(p)
        m = case_metrics(p, r)
        self.assertEqual(m['classification'], 'positive')
        self.assertAlmostEqual(m['priority_gap'], .5, places=6)
        self.assertTrue(m['decomposition_available'])
        self.assertLess(audit_case(p, r)['max_error'], 2e-5)

    def test_changed_minimum_and_raw_failure_retained(self):
        p = conflict(eta=.5)
        r = solve_case(p)
        m = case_metrics(p, r)
        self.assertEqual(m['status'], 'optimal')
        self.assertEqual(m['raw_status'], 'infeasible')
        self.assertEqual(m['raw_failure'], 'cycle_shortfall')
        self.assertFalse(m['same_call_minimum'])
        self.assertFalse(m['decomposition_available'])
        self.assertTrue(np.isnan(m['sorting_gap']))
        self.assertAlmostEqual(m['call_minimum_change'], .5, places=6)
        self.assertLess(audit_case(p, r)['max_error'], 2e-5)

    def test_rigid_failure_does_not_remove_joint_case(self):
        p = Problem([(0, 3, 1., 1.)], np.ones(4), np.ones(4),
                    np.ones(4)*2, .1, [0], .5, eta=1.)
        r = solve_case(p)
        m = case_metrics(p, r)
        self.assertEqual(m['rigid_status'], 'infeasible')
        self.assertEqual(m['status'], 'optimal')
        self.assertTrue(np.isnan(m['rigid_energy']))
        self.assertLess(audit_case(p, r)['max_error'], 2e-5)

    def test_nonunit_dt(self):
        p = conflict(dt=.5)
        r = solve_case(p)
        m = case_metrics(p, r)
        self.assertAlmostEqual(m['priority_gap'], .25, places=6)
        self.assertLess(audit_case(p, r)['max_error'], 2e-5)

    def test_zero_gap_kept(self):
        p = conflict(response=1.)
        r = solve_case(p)
        self.assertEqual(case_metrics(p, r)['classification'], 'no_resolved_gap')
        self.assertLess(audit_case(p, r)['max_error'], 2e-5)

    def test_tampered_evidence_rejected(self):
        p = conflict()
        r = solve_case(p)
        r['stages']['priority']['soc'][0] += .1
        with self.assertRaises(AssertionError):
            audit_case(p, r)


if __name__ == '__main__':
    unittest.main()
