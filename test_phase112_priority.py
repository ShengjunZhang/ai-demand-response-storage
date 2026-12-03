import copy
import unittest

import numpy as np

from transition_assets.phase109_sizing import Problem, size
from transition_assets.phase110_boundary import electrical_schedule
from transition_assets.phase112_priority import audit_stage, compare_priority, classify_gap


def conflict(eta=1., dt=1., response=.5):
    return Problem([(1, 3, dt, 1.)], np.array([0., 0., 1., 0.]),
                   np.ones(4), np.ones(4), 1., [1], response, eta=eta, dt=dt)


class PriorityTests(unittest.TestCase):
    def test_priority_conflict(self):
        p = conflict()
        r = compare_priority(p)
        self.assertAlmostEqual(r['minimum']['objective_value'], 0., places=6)
        self.assertAlmostEqual(r['priority']['objective_value'], 1., places=6)
        self.assertAlmostEqual(r['joint']['objective_value'], .5, places=6)
        self.assertEqual(classify_gap(.5), 'positive')
        for w in r.values():
            self.assertLess(audit_stage(p, w), 2e-5)

    def test_sorting_only(self):
        p = Problem([(0, 4, 1., 1.)], np.array([1., 1., 0., 0.]),
                    np.ones(4), np.ones(4), 1., [0], .5, eta=1.)
        old = electrical_schedule(p)
        original = size(p, old['compute'])
        self.assertAlmostEqual(original['energy'], 2., places=6)
        r = compare_priority(p)
        self.assertAlmostEqual(r['priority']['objective_value'], 0., places=6)
        self.assertAlmostEqual(r['joint']['objective_value'], 0., places=6)

    def test_positive_capacity_but_no_priority_gap(self):
        r = compare_priority(conflict(response=1.))
        self.assertAlmostEqual(r['priority']['objective_value'], 1., places=6)
        self.assertAlmostEqual(r['joint']['objective_value'], 1., places=6)

    def test_cyclic_feasibility_changes_call_minimum(self):
        p = conflict(eta=.5)
        old = electrical_schedule(p)
        self.assertAlmostEqual(old['event_allocation'], 0., places=6)
        self.assertEqual(size(p, old['compute'])['status'], 'infeasible')
        r = compare_priority(p)
        self.assertAlmostEqual(r['minimum']['objective_value'], .5, places=6)
        for w in r.values():
            self.assertLess(audit_stage(p, w), 2e-5)

    def test_nonunit_time_step(self):
        p = conflict(dt=.5)
        r = compare_priority(p)
        self.assertAlmostEqual(r['priority']['objective_value'], .5, places=6)
        self.assertAlmostEqual(r['joint']['objective_value'], .25, places=6)

    def test_no_tasks(self):
        p = Problem([], np.ones(2), np.ones(2), np.array([1., 3.]),
                    1., [0], .5, eta=1.)
        r = compare_priority(p)
        self.assertAlmostEqual(r['minimum']['objective_value'], 0., places=6)
        for key in ['priority', 'joint']:
            self.assertAlmostEqual(r[key]['objective_value'], 1., places=6)
        for w in r.values():
            self.assertLess(audit_stage(p, w), 2e-5)

    def test_import_floor_failure(self):
        r = compare_priority(conflict(response=2.))
        self.assertTrue(all(w['status'] == 'infeasible' for w in r.values()))

    def test_power_failure(self):
        p = conflict()
        p.fixed[2] = 3.
        r = compare_priority(p)
        self.assertEqual(r['joint']['status'], 'infeasible')

    def test_cycle_failure(self):
        p = Problem([], np.ones(2), np.ones(2), np.ones(2), 1., [0], .5)
        r = compare_priority(p)
        self.assertEqual(r['minimum']['status'], 'infeasible')

    def test_near_zero_reporting(self):
        self.assertEqual(classify_gap(1e-6), 'no_resolved_gap')
        self.assertEqual(classify_gap(-1e-6), 'no_resolved_gap')
        self.assertEqual(classify_gap(3e-5), 'positive')
        with self.assertRaises(ValueError):
            classify_gap(-3e-5)
        with self.assertRaises(ValueError):
            classify_gap(float('nan'))

    def test_tampering_rejected(self):
        p = conflict()
        w = compare_priority(p)['priority']
        for key in ['grid', 'q', 'soc']:
            bad = copy.deepcopy(w)
            bad[key][0] += 1.
            self.assertGreater(audit_stage(p, bad), .1)
        bad = copy.deepcopy(w)
        bad['dual_certificate']['equality'][0] += 1.
        self.assertGreater(audit_stage(p, bad), .1)
        bad = copy.deepcopy(w)
        bad['event_cap'] += 1.
        self.assertGreater(audit_stage(p, bad), .1)

    def test_nonfinite_or_wrong_identity(self):
        p = conflict()
        w = compare_priority(p)['priority']
        bad = copy.deepcopy(w)
        bad['stage_x'][0] = np.nan
        self.assertEqual(audit_stage(p, bad), np.inf)
        bad = copy.deepcopy(w)
        bad['qt'][0] = 0
        self.assertEqual(audit_stage(p, bad), np.inf)
        bad = copy.deepcopy(w)
        bad['dual_certificate']['upper'] = []
        self.assertEqual(audit_stage(p, bad), np.inf)

    def test_seeded_full_model_agreement(self):
        rng = np.random.default_rng(112)
        for _ in range(40):
            p = Problem([(0, 4, 1., 1.)], rng.uniform(.2, 1., 4),
                        np.ones(4), rng.uniform(.8, 2., 4),
                        float(rng.uniform(.2, 1.)), [1], .2,
                        eta=float(rng.uniform(.7, 1.)))
            old = size(p)
            r = compare_priority(p)
            self.assertEqual(old['status'], r['joint']['status'])
            if old['status'] != 'optimal':
                continue
            self.assertAlmostEqual(old['energy'], r['joint']['objective_value'], delta=2e-5)
            self.assertGreaterEqual(r['priority']['objective_value'] - r['joint']['objective_value'], -2e-5)
            for w in r.values():
                self.assertLess(audit_stage(p, w), 2e-5)


if __name__ == '__main__':
    unittest.main()
