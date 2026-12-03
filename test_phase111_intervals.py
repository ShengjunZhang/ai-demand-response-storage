import unittest
import numpy as np
from transition_assets.phase109_sizing import Problem,size
from transition_assets.phase110_boundary import import_caps,physical_error
from transition_assets.phase111_intervals import capacity_profile,mandatory_work,interval_pressure


def fixture(headroom,eta=1.,alpha=.5,power=10.,dt=1.):
    a=np.array(headroom,float);fixed=np.full(len(a),10.)
    events=[int(np.argmin(a))]
    return Problem([],fixed,np.ones(len(a)),fixed+a,power,events,0.,eta,alpha,dt)


class IntervalTests(unittest.TestCase):
    def check(self,p,expected=None):
        r=capacity_profile(p,np.zeros(p.T));lp=size(p,compute=np.zeros(p.T))
        self.assertEqual(r['status']=='optimal',lp['status']=='optimal')
        if r['status']=='optimal':
            self.assertAlmostEqual(r['energy'],lp['energy'],places=6)
            self.assertLess(physical_error(p,r['witness']),2e-5)
            if expected is not None:self.assertAlmostEqual(r['energy'],expected,places=7)
        return r

    def test_prefix_deficit(self):
        r=self.check(fixture([-2,3,0]),4.)
        self.assertEqual(r['window']['kind'],'prefix')

    def test_internal_deficit(self):
        r=self.check(fixture([3,-2,3,0]),2.)
        self.assertEqual(r['window']['kind'],'internal')
        self.assertEqual((r['window']['start'],r['window']['end']),(1,2))

    def test_suffix_restore(self):
        r=self.check(fixture([3,-2]),4.)
        self.assertEqual(r['window']['kind'],'suffix')

    def test_multiple_deficits(self):self.check(fixture([2,-1,0,-2,2,0]),3.)
    def test_losses(self):self.check(fixture([-1,3,0],eta=.8),2.5)
    def test_fraction_and_step(self):self.check(fixture([-1,3,0],alpha=.25,dt=.5),2.)
    def test_saturated_charging(self):self.check(fixture([9,-1,-1,9],power=1.),2.)
    def test_cycle_failure(self):self.assertEqual(self.check(fixture([-1,0]))['status'],'cycle_shortfall')
    def test_power_failure(self):self.assertEqual(self.check(fixture([-2,3],power=1.))['status'],'power_shortfall')
    def test_zero_energy(self):self.check(fixture([1,0,1]),0.)
    def test_endpoint_condition_matters(self):
        r=self.check(fixture([-2,3,0]),4.)
        self.assertAlmostEqual(r['class_bounds']['internal']['value'],2.)

    def test_malformed(self):
        p=fixture([1,-1,1])
        for u in [[0,0],[0,np.nan,0],[0,-1,0]]:
            with self.assertRaises(ValueError):capacity_profile(p,u)
        p.soc_fraction=1.
        with self.assertRaises(ValueError):capacity_profile(p,np.zeros(3))

    def test_mandatory_work(self):
        p=fixture([1,0,1,0]);p.jobs=[(0,4,3.,1.),(1,3,2.,1.)]
        self.assertAlmostEqual(mandatory_work(p,1,3),3.)
        self.assertAlmostEqual(mandatory_work(p,0,4),5.)

    def test_solver_roundoff_uses_frozen_tolerance(self):
        p=fixture([1,-1,1])
        r=capacity_profile(p,[-1e-8,0,0])
        self.assertLess(physical_error(p,r['witness']),2e-5)

    def test_exhaustive_intervals_and_random_lp(self):
        rng=np.random.default_rng(111)
        for _ in range(120):
            T=int(rng.integers(2,14))
            p=fixture(rng.uniform(-2,3,T),eta=float(rng.uniform(.6,1)),
                      alpha=float(rng.uniform(.1,.9)),power=float(rng.uniform(.5,3)),
                      dt=float(rng.choice([.25,1.])))
            r=self.check(p)
            if r['status']!='optimal':continue
            h=import_caps(p);delta=h-p.fixed
            f=np.where(delta>=0,p.eta*np.minimum(p.power,delta),delta/p.eta)*p.dt
            candidates=[0.]
            for i in range(T):
                for j in range(i+1,T+1):
                    candidates.append(-sum(f[i:j]))
            for j in range(1,T+1):candidates.append(-sum(f[:j])/p.soc_fraction)
            for i in range(T):candidates.append(-sum(f[i:])/(1-p.soc_fraction))
            self.assertAlmostEqual(r['energy'],max(candidates),places=7)
            self.assertAlmostEqual(interval_pressure(r['increment'],r['window']),r['energy'],places=7)

if __name__=='__main__':unittest.main()
