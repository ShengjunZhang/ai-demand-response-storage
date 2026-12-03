import unittest
import numpy as np
from transition_assets.phase109_sizing import Problem, size, schedule, compare, verify
from transition_assets.phase109_audit import battery_dual_error, task_dual_error, task_error

class SizingTests(unittest.TestCase):
    def toy(self):
        return Problem(jobs=[(0,3,1.,1.)],fixed=np.ones(3),capacity=np.ones(3),
                       feeder=np.full(3,3.),power=1.,events=[0,1],response=.5,
                       eta=1.,soc_fraction=1.)

    def test_analytic_energy(self):
        p=self.toy();rigid=size(p,compute=p.reference())
        self.assertAlmostEqual(rigid['energy'],1.,places=7)
        joint=size(p);self.assertAlmostEqual(joint['energy'],.5,places=7)

    def test_certificate_and_attainment(self):
        c=compare(self.toy())
        self.assertLessEqual(c['saving'],c['upper_saving']+1e-6)
        self.assertLessEqual(c['attained_saving'],c['saving']+1e-6)

    def test_deadline_no_value(self):
        p=self.toy();p.jobs=[(0,1,1.,1.)]
        c=compare(p);self.assertAlmostEqual(c['saving'],0,places=7)
        self.assertAlmostEqual(c['upper_saving'],0,places=7)

    def test_no_export_floor(self):
        p=self.toy();p.fixed=np.zeros(3)
        self.assertEqual(size(p)['status'],'infeasible')

    def test_hardware_infeasibility(self):
        p=self.toy();p.power=.1
        self.assertEqual(size(p,compute=p.reference())['status'],'infeasible')

    def test_tampering(self):
        p=self.toy();r=size(p);r['grid'][0]+=1
        self.assertGreater(verify(p,r),.5)

    def test_upper_bound_without_gain(self):
        p=self.toy();p.response=0
        c=compare(p);self.assertAlmostEqual(c['saving'],0,places=7)

    def test_price_schedule_work(self):
        p=self.toy();q=schedule(p,np.array([1.,2.,0.]))
        self.assertAlmostEqual(sum(q['compute']),1,places=7)
        self.assertAlmostEqual(q['compute'][2],1,places=7)

    def test_lossy_terminal(self):
        p=self.toy();p.eta=.95;p.soc_fraction=.5
        r=size(p);self.assertLess(verify(p,r),1e-6)
        self.assertAlmostEqual(r['soc'][0],r['soc'][-1],places=7)

    def test_dual_support_finite_perturbation(self):
        p=self.toy();r=size(p,compute=p.reference())
        u=np.array([.25,0,.75]);s=size(p,compute=u)
        bound=r['energy']+np.dot(r['lambda'],u-p.reference())
        self.assertGreaterEqual(s['energy']+1e-7,bound)

    def test_saved_battery_dual(self):
        p=self.toy();r=size(p,compute=p.reference())
        self.assertLess(battery_dual_error(p,r),1e-6)
        r['dual_certificate']['equality'][0]+=1
        self.assertGreater(battery_dual_error(p,r),.5)

    def test_saved_task_dual(self):
        p=self.toy();weights=np.array([1.,2.,0.]);r=schedule(p,weights)
        self.assertLess(task_dual_error(p,r,weights),1e-6)
        r['dual_certificate']['equality'][0]+=1
        self.assertGreater(task_dual_error(p,r,weights),.5)

    def test_task_evidence_required(self):
        p=self.toy();r=schedule(p,np.zeros(3))
        self.assertLess(task_error(p,r),1e-6)
        r['q']=[]
        self.assertGreater(task_error(p,r),.5)

    def test_disconnected_task_profile(self):
        p=self.toy();r=schedule(p,np.zeros(3));r['compute'][0]+=1
        self.assertGreater(task_error(p,r),.5)

    def test_omitted_legal_task_column(self):
        p=self.toy();weights=np.array([1.,0.,0.])
        r=dict(q=[1.],qj=[0],qt=[0],compute=[1.,0.,0.],weighted_value=1.,
               dual_certificate=dict(equality=[1.],inequality=[0.,0.,0.],lower=[0.],upper=[0.]))
        self.assertGreater(task_dual_error(p,r,weights),.5)

    def test_missing_dual_rejected(self):
        p=self.toy();r=size(p,compute=p.reference());del r['dual_certificate']
        self.assertEqual(battery_dual_error(p,r),np.inf)

    def test_nonfinite_dual_rejected(self):
        p=self.toy();r=size(p,compute=p.reference())
        r['dual_certificate']['lower'][0]=float('nan')
        self.assertEqual(battery_dual_error(p,r),np.inf)

    def test_wrong_upper_dimension_rejected(self):
        p=self.toy();r=schedule(p,np.zeros(3));r['dual_certificate']['upper']=[]
        self.assertEqual(task_dual_error(p,r,np.zeros(3)),np.inf)

if __name__=='__main__':unittest.main()
