import unittest
import numpy as np
from transition_assets.phase108_site import Site, solve, check, recovery_identity, edf_greedy


class SiteTests(unittest.TestCase):
    def site(self, jobs, **kwargs):
        return Site(jobs=jobs, T=6, capacity=2, feeder=2, **kwargs)

    def test_rigid_has_no_response(self):
        s = self.site([(0, 4, 2., 1.)])
        r = solve(s, [0, 1], flexible=False)
        self.assertAlmostEqual(r["relief"], 0)

    def test_work_can_move_but_not_disappear(self):
        s = self.site([(0, 4, 2., 1.)])
        r = solve(s, [0, 1])
        self.assertAlmostEqual(r["relief"], 1)
        self.assertLess(check(s, [0, 1], r), 1e-6)
        self.assertAlmostEqual(sum(r["compute"]), 2)

    def test_deadline_blocks_delay(self):
        s = self.site([(0, 2, 2., 1.)])
        r = solve(s, [0, 1])
        self.assertAlmostEqual(r["relief"], 0)

    def test_battery_restored_with_losses(self):
        s = self.site([(0, 4, 4., 1.)], energy=2, power=1, soc_fraction=1)
        r = solve(s, [0, 1], flexible=False)
        self.assertAlmostEqual(r["relief"], .95)
        self.assertGreater(sum(r["grid"]), 4)
        self.assertLess(check(s, [0, 1], r), 1e-6)
        self.assertLess(abs(recovery_identity(s, r)), 1e-6)

    def test_second_event_reduces_independent_offer(self):
        s = self.site([(0, 4, 4., 1.)], energy=2, power=1, soc_fraction=1, eta=1)
        a = solve(s, [0, 1], flexible=False)
        b = solve(s, [0, 1, 2, 3], flexible=False)
        self.assertAlmostEqual(a["relief"], 1)
        self.assertAlmostEqual(b["relief"], .5)

    def test_tampering_detected(self):
        s = self.site([(0, 4, 2., 1.)])
        r = solve(s, [0, 1])
        r["grid"][0] += 1
        self.assertGreater(check(s, [0, 1], r), .9)

    def test_infeasible_work_not_shed(self):
        s = self.site([(0, 1, 3., 1.)])
        self.assertEqual(solve(s, [0])["status"], "infeasible")

    def test_joint_contains_standalone_sets(self):
        s = self.site([(0, 4, 2., 1.)], energy=1, power=.5)
        j = solve(s, [0, 1])
        b = solve(s, [0, 1], flexible=False)
        w = solve(self.site([(0, 4, 2., 1.)]), [0, 1])
        self.assertGreaterEqual(j["relief"] + 1e-7, max(b["relief"], w["relief"]))

    def test_shared_recovery_counterexample(self):
        jobs = [(0, 2, 1., 1.), (0, 1, 1., 1.), (1, 2, 1., 1.)]
        s = Site(jobs, T=2, capacity=2, feeder=2, energy=1, power=1, eta=1, soc_fraction=1)
        joint = solve(s, [0])
        battery = solve(s, [0], flexible=False)
        workload = solve(Site(jobs, T=2, capacity=2, feeder=2), [0])
        self.assertAlmostEqual(joint["relief"], 1)
        self.assertAlmostEqual(battery["relief"] + workload["relief"], 2)

    def test_zero_standalone_workload_can_help_storage(self):
        jobs = [(0, 3, 1., 1.)]
        s = Site(jobs, T=3, capacity=1, feeder=3, idle=1, energy=1, power=1, eta=1, soc_fraction=1)
        joint = solve(s, [0,1])
        battery = solve(s, [0,1], flexible=False)
        workload = solve(Site(jobs,T=3,capacity=1,feeder=3,idle=1), [0,1])
        self.assertAlmostEqual(workload["relief"], 0)
        self.assertAlmostEqual(battery["relief"], .5)
        self.assertAlmostEqual(joint["relief"], 1)

    def test_heuristic_must_supply_background(self):
        s=Site([(0,1,0.,1.)],T=2,capacity=1,feeder=2,idle=1)
        self.assertFalse(edf_greedy(s,[0],1.))


if __name__ == "__main__":
    unittest.main()
