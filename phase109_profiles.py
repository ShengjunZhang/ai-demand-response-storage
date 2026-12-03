"""Fixed-profile capacity diagnostic, separate from the divisible-task bounds."""
import math
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import vstack
from .phase108_site import Rows
from .phase109_sizing import size,verify

def profile_size(p):
    T=p.T;by_job=[[] for _ in p.jobs];by_t=[[] for _ in range(T)];choices=[]
    for j,(a,b,w,v) in enumerate(p.jobs):
        length=math.ceil(w/v/p.dt-1e-10)
        for start in range(a,b-length+1):
            k=len(choices);choices.append((j,start));by_job[j].append(k)
            for offset in range(length):
                by_t[start+offset].append((k,min(v,max(0.,w/p.dt-v*offset))))
    ny=len(choices);grid=np.arange(ny,ny+T);charge=grid+T;discharge=charge+T
    soc=np.arange(ny+3*T,ny+4*T+1);energy=ny+4*T+1;n=energy+1
    eq,ub=Rows(n),Rows(n)
    for ids in by_job:eq.add([(k,1) for k in ids],1)
    for t in range(T):
        eq.add([(grid[t],1),(charge[t],-1),(discharge[t],1)]+[(k,-v) for k,v in by_t[t]],p.fixed[t])
        eq.add([(soc[t+1],1),(soc[t],-1),(charge[t],-p.eta*p.dt),(discharge[t],p.dt/p.eta)],0)
        ub.add(by_t[t],p.capacity[t]);ub.add([(charge[t],1),(discharge[t],1)],p.power)
    for k in soc:ub.add([(k,1),(energy,-1)],0)
    for k in [soc[0],soc[-1]]:eq.add([(k,1),(energy,-p.soc_fraction)],0)
    caps=p.feeder.copy();caps[p.events]=np.minimum(caps[p.events],(p.fixed+p.reference())[p.events]-p.response)
    if min(caps)<-1e-8:return dict(status='infeasible',reason='reference_floor')
    upper=np.r_[np.ones(ny),np.maximum(0,caps),np.full(2*T,p.power),np.full(T+2,np.inf)]
    c=np.zeros(n);c[energy]=1
    cons=LinearConstraint(vstack([eq.matrix(),ub.matrix()]),np.r_[eq.b,np.full(len(ub.b),-np.inf)],np.r_[eq.b,ub.b])
    r=milp(c,integrality=np.r_[np.ones(ny),np.zeros(n-ny)],bounds=Bounds(np.zeros(n),upper),
           constraints=cons,options=dict(time_limit=60,mip_rel_gap=1e-6))
    if r.x is None:return dict(status='infeasible' if r.status==2 else 'no_incumbent',message=r.message)
    starts=[None]*len(p.jobs)
    for k,(j,start) in enumerate(choices):
        if r.x[k]>.5:starts[j]=start
    assert all(k is not None for k in starts)
    q=[];qj=[];qt=[];u=np.zeros(T)
    for j,(_,b,w,v) in enumerate(p.jobs):
        for t in range(starts[j],min(b,T)):
            value=min(v,max(0.,w/p.dt-v*(t-starts[j])))
            if value>0:q.append(value);qj.append(j);qt.append(t);u[t]+=value
    witness=size(p,compute=u)
    assert witness['status']=='optimal'
    witness.update(q=np.array(q),qj=np.array(qj),qt=np.array(qt))
    assert verify(p,witness)<2e-5
    return dict(status='optimal' if r.status==0 else 'time_limit_feasible',energy=witness['energy'],
                lower_bound=float(r.mip_dual_bound),gap=float(r.mip_gap),starts=starts,witness=witness)
