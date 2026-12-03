"""Equal-service battery sizing and primal/dual bounds for task flexibility."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from .phase108_site import Rows

OPTIONS=dict(primal_feasibility_tolerance=1e-7,dual_feasibility_tolerance=1e-7,time_limit=90)

@dataclass
class Problem:
    jobs:list
    fixed:np.ndarray
    capacity:np.ndarray  # Allocation left after fixed tasks, before flexible tasks.
    feeder:np.ndarray
    power:float
    events:list
    response:float
    eta:float=.95
    soc_fraction:float=.5
    dt:float=1.

    @property
    def T(self):return len(self.fixed)

    def reference(self):
        u=np.zeros(self.T)
        for a,b,w,v in self.jobs:
            for t in range(a,min(b,self.T)):
                u[t]+=min(v,max(0.,w/self.dt-v*(t-a)))
        return u

def task_indices(p):
    tj,tt=[],[];by_job=[[] for _ in p.jobs];by_t=[[] for _ in range(p.T)];bounds=[]
    for j,(a,b,w,v) in enumerate(p.jobs):
        for t in range(a,min(b,p.T)):
            k=len(tj);tj.append(j);tt.append(t);by_job[j].append(k);by_t[t].append(k)
            bounds.append((0,v))
    return np.array(tj,int),np.array(tt,int),by_job,by_t,bounds

def solve_lp(c,eq,ub,bounds):
    r=linprog(c,A_eq=eq.matrix() if eq.b else None,b_eq=eq.b or None,
              A_ub=ub.matrix() if ub.b else None,b_ub=ub.b or None,
              bounds=bounds,method='highs-ds',options=OPTIONS)
    if r.status==2:return None,'infeasible'
    if not r.success:raise RuntimeError(r.message)
    return r,'optimal'

def dual_residual(r,c,eq,ub,bounds):
    stationarity=eq.matrix().T@r.eqlin.marginals+ub.matrix().T@r.ineqlin.marginals
    stationarity+=r.lower.marginals+r.upper.marginals
    value=np.dot(eq.b,r.eqlin.marginals)+np.dot(ub.b,r.ineqlin.marginals)
    for k,(lo,hi) in enumerate(bounds):
        if lo is not None:value+=lo*r.lower.marginals[k]
        if hi is not None:value+=hi*r.upper.marginals[k]
    residual=max(float(np.max(abs(stationarity-c))),abs(value-r.fun),
                 float(np.max(r.ineqlin.marginals,initial=0)),
                 float(np.max(-r.lower.marginals,initial=0)),
                 float(np.max(r.upper.marginals,initial=0)))
    return residual,float(value)


def dual_record(r):
    return dict(equality=r.eqlin.marginals.copy(),inequality=r.ineqlin.marginals.copy(),
                lower=r.lower.marginals.copy(),upper=r.upper.marginals.copy())

def size(p,compute=None):
    T,dt=p.T,p.dt;reference=p.fixed+p.reference()
    caps=p.feeder.copy();caps[p.events]=np.minimum(caps[p.events],reference[p.events]-p.response)
    if min(caps)<-1e-8:return dict(status='infeasible',reason='reference_import_floor')
    caps=np.maximum(0,caps)
    if compute is None:
        tj,tt,by_job,by_t,bounds=task_indices(p)
    else:
        tj=tt=np.array([],int);by_job=[];by_t=[[] for _ in range(T)];bounds=[]
        compute=np.asarray(compute,float)
        if np.max(compute-p.capacity)>1e-7 or min(compute)<-1e-7:
            return dict(status='infeasible',reason='fixed_schedule_capacity')
    nq=len(tt);grid=np.arange(nq,nq+T);charge=grid+T;discharge=charge+T
    soc=np.arange(nq+3*T,nq+4*T+1);energy=nq+4*T+1;n=energy+1
    bounds+=list(zip(np.zeros(T),caps))+[(0,p.power)]*(2*T)+[(0,None)]*(T+2)
    eq,ub=Rows(n),Rows(n)
    for j,ids in enumerate(by_job):eq.add([(k,dt) for k in ids],p.jobs[j][2])
    grid_rows=[]
    for t in range(T):
        grid_rows.append(len(eq.b))
        eq.add([(grid[t],1),(charge[t],-1),(discharge[t],1)]+[(k,-1) for k in by_t[t]],
               p.fixed[t]+(compute[t] if compute is not None else 0))
        eq.add([(soc[t+1],1),(soc[t],-1),(charge[t],-p.eta*dt),(discharge[t],dt/p.eta)],0)
        ub.add([(charge[t],1),(discharge[t],1)],p.power)
        if compute is None:ub.add([(k,1) for k in by_t[t]],p.capacity[t])
    for k in soc:ub.add([(k,1),(energy,-1)],0)
    for k in [soc[0],soc[-1]]:eq.add([(k,1),(energy,-p.soc_fraction)],0)
    obj=np.zeros(n);obj[energy]=1
    r,status=solve_lp(obj,eq,ub,bounds)
    if r is None:return dict(status=status,reason='physical_constraints')
    dual_err,dual_value=dual_residual(r,obj,eq,ub,bounds)
    certificate=dual_record(r)
    lam=np.array(r.eqlin.marginals)[grid_rows]
    e=float(r.x[energy]);original_obj=float(r.fun)
    bounds[energy]=(max(0,e-1e-8),e+1e-8)
    obj[:]=0;obj[charge]=dt;obj[discharge]=dt
    r2,status=solve_lp(obj,eq,ub,bounds)
    if r2 is None:raise RuntimeError('Throughput refinement infeasible')
    x=r2.x
    u=np.bincount(tt,weights=x[:nq],minlength=T) if compute is None else compute
    out=dict(status='optimal',energy=e,primal_energy=float(x[energy]),compute=u,grid=x[grid],
             charge=x[charge],discharge=x[discharge],soc=x[soc],lambda_=lam,
             dual_residual=dual_err,dual_value=dual_value,objective=original_obj,
             q=x[:nq],qj=tj,qt=tt,reference=reference)
    if compute is not None:out['dual_certificate']=certificate
    out['lambda']=out.pop('lambda_')
    out['residual']=verify(p,out)
    if max(out['residual'],dual_err)>2e-5:raise RuntimeError(('residual',out['residual'],dual_err))
    return out

def verify(p,r):
    if r['status']!='optimal':return 0.
    u,g,c,z,s=[np.asarray(r[k],float) for k in ['compute','grid','charge','discharge','soc']]
    e=r.get('primal_energy',r['energy']);dt=p.dt
    errors=[np.max(abs(g-p.fixed-u-c+z)),np.max(abs(np.diff(s)-(p.eta*c-z/p.eta)*dt)),
            np.max(u-p.capacity),np.max(g-p.feeder),np.max(c+z-p.power),np.max(s-e),
            abs(s[0]-p.soc_fraction*e),abs(s[-1]-p.soc_fraction*e),
            np.max(g[p.events]+p.response-(p.fixed+p.reference())[p.events]),
            abs(np.sum(g-p.fixed-u)*dt-(1-p.eta**2)*np.sum(c)*dt)]
    for a in [u,g,c,z,s]:errors.append(-float(np.min(a)))
    errors.append(float(np.max(np.minimum(c,z))))
    q=np.asarray(r.get('q',[]));qj=np.asarray(r.get('qj',[]),int);qt=np.asarray(r.get('qt',[]),int)
    if len(q):
        work=np.bincount(qj,weights=q*dt,minlength=len(p.jobs))
        errors.extend([np.max(abs(work-np.array([j[2] for j in p.jobs]))),
                       np.max(abs(np.bincount(qt,weights=q,minlength=p.T)-u)), -float(min(q))])
        for value,j,t in zip(q,qj,qt):
            a,b,w,v=p.jobs[j];errors.append(value-v)
            if not a<=t<b:errors.append(abs(value))
    return float(max(errors))

def schedule(p,weights,earliest=False):
    tj,tt,by_job,by_t,bounds=task_indices(p);n=len(tt)
    eq,ub=Rows(n),Rows(n)
    for j,ids in enumerate(by_job):eq.add([(k,p.dt) for k in ids],p.jobs[j][2])
    for t,ids in enumerate(by_t):ub.add([(k,1) for k in ids],p.capacity[t])
    obj=np.asarray(weights)[tt]
    r,status=solve_lp(obj,eq,ub,bounds)
    if r is None:raise RuntimeError('Reference should make task polytope nonempty')
    first=float(r.fun)
    certificate=dual_record(r)
    if earliest:
        ub.add([(k,float(v)) for k,v in enumerate(obj) if v],first+1e-8)
        r,status=solve_lp(tt.astype(float),eq,ub,bounds)
        if r is None:raise RuntimeError('Task refinement failed')
    return dict(compute=np.bincount(tt,weights=r.x,minlength=p.T),q=r.x,qj=tj,qt=tt,weighted_value=first,
                dual_certificate=certificate)

def compare(p,keep=True):
    u0=p.reference();rigid=size(p,compute=u0);joint=size(p)
    weights=np.zeros(p.T);weights[p.events]=1
    simple_q=schedule(p,weights,earliest=True)
    simple=size(p,compute=simple_q['compute'])
    simple.update({k:simple_q[k] for k in ['q','qj','qt']})
    result=dict(rigid_status=rigid['status'],joint_status=joint['status'],simple_status=simple['status'])
    witnesses=dict(rigid=rigid,joint=joint,simple=simple)
    for name,r in witnesses.items():
        result[name+'_energy']=r.get('energy')
        if r['status']=='optimal':assert verify(p,r)<2e-5
    if rigid['status']=='optimal':
        assert joint['status']=='optimal'
        priced=schedule(p,rigid['lambda'])
        upper=float(np.dot(rigid['lambda'],u0)-priced['weighted_value'])
        result['upper_saving']=max(0,upper)
        result['saving']=rigid['energy']-joint['energy']
        best=rigid;theta_best=0.
        reference_q=np.array([min(p.jobs[j][3],max(0.,p.jobs[j][2]/p.dt-p.jobs[j][3]*(t-p.jobs[j][0])))
                              for j,t in zip(priced['qj'],priced['qt'])])
        for theta in [.25,.5,1.]:
            candidate=size(p,compute=(1-theta)*u0+theta*priced['compute'])
            if candidate['status']=='optimal':
                candidate.update(q=(1-theta)*reference_q+theta*priced['q'],qj=priced['qj'],qt=priced['qt'])
                assert verify(p,candidate)<2e-5
            if candidate['status']=='optimal' and candidate['energy']<best['energy']:
                best=candidate;theta_best=theta
        result.update(attained_saving=rigid['energy']-best['energy'],price_energy=best['energy'],price_theta=theta_best,
                      certified_zero=upper<=1e-6)
        assert -2e-5<=result['saving']<=max(0,upper)+2e-5
        assert result['attained_saving']<=result['saving']+2e-5
        witnesses.update(priced_schedule=priced,price_candidate=best)
    if keep:result['witnesses']=witnesses
    return result
