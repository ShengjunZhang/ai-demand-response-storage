import unittest
from dataclasses import replace

from transition_assets.phase117_rolling import Config, Job, replay, score


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(horizon=5, feeder=4, compute=8, power=2, energy=4,
                          response=1, calls=(1, 2), eta=1)

    def run_case(self, jobs, fixed, mode, cfg=None):
        c = cfg or self.cfg
        stream = ((load, [j for j in jobs if j.a == t]) for t, load in enumerate(fixed))
        tr, q = replay(c, stream, mode)
        return tr, q, score(c, jobs, fixed, tr, q)

    def test_mutating_future_jobs_and_background_preserves_prefix(self):
        for mode in ('call_first', 'recharge_aware'):
            j = [Job('a', 0, 4, 4, 2)]
            x, q, _ = self.run_case(j, [2]*5, mode)
            y, r, _ = self.run_case(j+[Job('b', 3, 5, 1, 1)], [2,2,2,7,0], mode)
            self.assertEqual(x[:3], y[:3])
            self.assertEqual([a for a in q if a['hour']<3], [a for a in r if a['hour']<3])

    def test_paid_work_and_final_soc(self):
        for mode in ('call_first', 'recharge_aware'):
            _, _, s = self.run_case([Job('a',0,4,2,1)], [2]*5, mode)
            self.assertTrue(s['pass_all'])
            self.assertEqual(s['terminal_error'], 0)

    def test_deadline_miss_retained_not_served_late(self):
        j=[Job('a',0,1,2,2)]
        _, q, s=self.run_case(j,[4]*5,'call_first',replace(self.cfg,compute=4))
        self.assertFalse(s['pass_all'])
        self.assertEqual(q,[])
        self.assertEqual(s['missed_work'],2)

    def test_negative_cap_not_clipped_in_audit(self):
        _, _, s=self.run_case([], [0]*5, 'recharge_aware')
        self.assertEqual(s['call_excess_peak'], 1)
        self.assertFalse(s['pass_all'])

    def test_charge_discharge_efficiency_and_nonexport(self):
        c=replace(self.cfg,eta=.8)
        tr, _, _ = self.run_case([], [2]*5,'call_first',c)
        self.assertAlmostEqual(tr[0]['soc1'],3.6)
        self.assertAlmostEqual(tr[1]['soc1'],2.35)
        self.assertTrue(all(r['grid']>=0 and min(r['charge'],r['discharge'])==0 for r in tr))

    def test_independent_audit_rejects_tampering(self):
        j=[Job('a',0,4,2,1)]
        tr, q, _=self.run_case(j,[2]*5,'call_first')
        with self.assertRaises(ValueError):
            score(self.cfg,j,[2]*5,tr,[dict(q[0],hour=4)]+q[1:])
        with self.assertRaises(ValueError):
            score(self.cfg,j,[2]*5,[dict(tr[0],grid=0)]+tr[1:],q)
