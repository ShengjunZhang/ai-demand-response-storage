import unittest
import numpy as np
from transition_assets.phase109_sizing import Problem,size
from transition_assets.phase110_boundary import fixed_boundary,boundary,electrical_schedule,audit_boundary

class BoundaryTests(unittest.TestCase):
    def base(self):
        return Problem([],np.ones(2),np.ones(2),np.array([1.,3.]),1.,[0],.5,eta=1.)

    def test_constructive_energy(self):
        p=self.base();r=fixed_boundary(p,np.zeros(2))
        self.assertEqual(r['status'],'finite_energy')
        self.assertAlmostEqual(r['witness']['energy'],1.)
        self.assertAlmostEqual(r['charge_energy_available'],1.)
        self.assertLess(r['physical_error'],1e-7)

    def test_cycle_failure_despite_power_feasibility(self):
        p=self.base();p.feeder=np.ones(2)
        r=boundary(p)
        self.assertEqual(r['status'],'cycle_shortfall')
        self.assertAlmostEqual(r['cycle_margin'],-.5)
        self.assertEqual(size(p)['status'],'infeasible')
        self.assertLess(audit_boundary(p,r),1e-6)

    def test_power_failure(self):
        p=self.base();p.power=.25
        r=boundary(p)
        self.assertEqual(r['status'],'power_shortfall')
        self.assertAlmostEqual(r['overload'],.25)
        self.assertLess(audit_boundary(p,r),1e-6)

    def test_lossy_and_non_simultaneous(self):
        p=self.base();p.eta=.8;r=fixed_boundary(p,np.zeros(2))
        self.assertEqual(r['status'],'finite_energy')
        self.assertAlmostEqual(r['discharge_energy_required'],.625)
        self.assertTrue(np.all(np.minimum(r['witness']['charge'],r['witness']['discharge'])==0))
        self.assertLess(r['physical_error'],1e-7)

    def test_deadline_changes_power_feasibility(self):
        p=Problem([(0,1,1.,1.)],np.zeros(2),np.ones(2),np.array([0.,2.]),.5,[0],0.,eta=1.)
        self.assertEqual(boundary(p)['status'],'power_shortfall')
        p.jobs=[(0,2,1.,1.)]
        r=boundary(p);self.assertEqual(r['status'],'finite_energy')
        self.assertLess(audit_boundary(p,r),1e-6)

    def test_profile_failure_is_not_system_failure(self):
        p=Problem([(0,2,1.,1.)],np.zeros(2),np.ones(2),np.array([0.,2.]),.5,[0],0.,eta=1.)
        self.assertEqual(fixed_boundary(p,p.reference())['status'],'power_shortfall')
        self.assertEqual(boundary(p)['status'],'finite_energy')

    def test_negative_import_cap(self):
        p=self.base();p.response=2.
        self.assertEqual(boundary(p)['status'],'negative_import_cap')

    def test_endpoint_scope(self):
        p=self.base();p.soc_fraction=0.
        with self.assertRaises(ValueError):boundary(p)

    def test_zero_battery(self):
        p=self.base();p.response=0.
        self.assertAlmostEqual(boundary(p)['witness']['energy'],0.)

    def test_electrical_comparator(self):
        p=Problem([(0,3,2.,1.)],np.ones(3),np.ones(3),np.array([2.,1.,2.]),.5,[0],.5,eta=1.)
        q=electrical_schedule(p)
        self.assertEqual(q['status'],'optimal')
        self.assertLessEqual(q['compute'][1],.5+1e-7)
        self.assertAlmostEqual(sum(q['compute']),2.)

    def test_certificate_tampering(self):
        p=self.base();r=boundary(p);r['cycle_certificate']['inequality']=[]
        self.assertEqual(audit_boundary(p,r),np.inf)

    def test_disconnected_oracle_profile(self):
        p=self.base();r=boundary(p);r['compute'][0]+=1.
        self.assertGreater(audit_boundary(p,r),.5)

    def test_wrong_task_column_identity(self):
        p=Problem([(0,2,1.,1.)],np.ones(2),np.ones(2),np.full(2,3.),1.,[0],0.,eta=1.)
        r=boundary(p);r['qt'][0]=1
        self.assertEqual(audit_boundary(p,r),np.inf)

    def test_nonfinite_certificate(self):
        p=self.base();r=boundary(p);r['power_certificate']['lower'][0]=np.nan
        self.assertEqual(audit_boundary(p,r),np.inf)
        r=boundary(p);r['witness']['grid'][0]=np.nan
        self.assertEqual(audit_boundary(p,r),np.inf)

    def test_random_small_oracle_agreement(self):
        rng=np.random.default_rng(110)
        for _ in range(24):
            p=Problem([(0,4,1.,1.)],rng.uniform(.5,1.,4),np.ones(4),
                      rng.uniform(.8,2.,4),float(rng.uniform(.1,1.)),[1],.3,eta=.95)
            r=boundary(p);exact=size(p)
            self.assertEqual(r['status']=='finite_energy',exact['status']=='optimal')
            self.assertLess(audit_boundary(p,r),2e-5)

if __name__=='__main__':unittest.main()
