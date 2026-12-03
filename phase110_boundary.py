"""Finite-energy feasibility at fixed power and an electrically bounded scheduler."""
import numpy as np
from .phase108_site import Rows
from .phase109_sizing import task_indices,solve_lp,dual_record,verify

TOL=2e-5

def physical_error(p,w):
    try:
        for key,n in [('compute',p.T),('grid',p.T),('charge',p.T),('discharge',p.T),('soc',p.T+1)]:
            a=np.asarray(w[key],float)
            if a.shape!=(n,) or not np.all(np.isfinite(a)):return np.inf
        for key in ['energy','primal_energy']:
            if key in w and (np.asarray(w[key]).ndim!=0 or not np.isfinite(w[key])):return np.inf
        if 'energy' not in w:return np.inf
        return verify(p,w)
    except (KeyError,ValueError,TypeError):return np.inf

def import_caps(p):
    if not 0 < p.soc_fraction < 1 or not 0 < p.eta <= 1:
        raise ValueError('Require interior endpoint SOC fraction and 0 < eta <= 1')
    if p.power < 0 or p.dt <= 0 or np.min(p.fixed)<0:
        raise ValueError('Require nonnegative load/power and positive time step')
    caps=p.feeder.copy().astype(float)
    caps[p.events]=np.minimum(caps[p.events],(p.fixed+p.reference())[p.events]-p.response)
    return caps

def fixed_boundary(p,compute):
    h=import_caps(p);u=np.asarray(compute,float)
    if np.min(h)<-TOL:return dict(status='negative_import_cap')
    h=np.maximum(h,0.)
    if np.min(u)<-TOL or np.max(u-p.capacity)>TOL:
        return dict(status='task_capacity_failure')
    load=p.fixed+u
    overload=float(np.max(load-h-p.power))
    if overload>TOL:return dict(status='power_shortfall',overload=overload)
    z=np.maximum(load-h,0.);available=np.minimum(p.power,np.maximum(h-load,0.))
    D=float(np.sum(z)*p.dt/p.eta);C=float(np.sum(available)*p.dt*p.eta)
    out=dict(discharge_energy_required=D,charge_energy_available=C,cycle_margin=C-D)
    if C-D < -TOL:return dict(status='cycle_shortfall',**out)
    c=available*(D/C) if C>0 else np.zeros(p.T)
    excursion=np.r_[0.,np.cumsum((p.eta*c-z/p.eta)*p.dt)]
    E=max(0.,-float(min(excursion))/p.soc_fraction,float(max(excursion))/(1-p.soc_fraction))
    witness=dict(status='optimal',energy=E,compute=u,grid=load+c-z,
                 charge=c,discharge=z,soc=p.soc_fraction*E+excursion)
    error=verify(p,witness)
    if error>TOL:raise RuntimeError(('construction',error))
    return dict(status='finite_energy',witness=witness,physical_error=error,**out)

def _model(p,kind):
    h=np.maximum(import_caps(p),0.)
    tj,tt,by_job,by_t,bounds=task_indices(p);nq=len(tt)
    n=nq+(1 if kind=='power' else p.T)
    bounds+= [(0,None)] if kind=='power' else [(None,None)]*p.T
    eq,ub=Rows(n),Rows(n)
    for j,ids in enumerate(by_job):eq.add([(k,p.dt) for k in ids],p.jobs[j][2])
    for t,ids in enumerate(by_t):
        us=[(k,1.) for k in ids]
        ub.add(us,p.capacity[t])
        if kind=='power':ub.add(us+[(nq,-1.)],h[t]+p.power-p.fixed[t])
        else:
            f=nq+t
            ub.add(us,h[t]+p.power-p.fixed[t])
            ub.add([(f,1.)],p.eta*p.power)
            ub.add([(f,1.)]+[(k,p.eta) for k in ids],p.eta*(h[t]-p.fixed[t]))
            ub.add([(f,1.)]+[(k,1/p.eta) for k in ids],(h[t]-p.fixed[t])/p.eta)
    obj=np.zeros(n)
    if kind=='power':obj[-1]=1.
    else:obj[nq:]=-p.dt
    return tj,tt,bounds,eq,ub,obj

def boundary(p):
    h=import_caps(p)
    if min(h)<-TOL:return dict(status='negative_import_cap')
    tj,tt,bounds,eq,ub,obj=_model(p,'power')
    r,status=solve_lp(obj,eq,ub,bounds)
    if r is None:raise RuntimeError('Source task polytope must be feasible')
    nq=len(tt)
    out=dict(overload=float(r.fun),power_q=r.x[:nq],power_certificate=dual_record(r))
    if r.fun>TOL:return dict(status='power_shortfall',**out)
    tj,tt,bounds,eq,ub,obj=_model(p,'cycle')
    r,status=solve_lp(obj,eq,ub,bounds)
    if r is None:raise RuntimeError('Zero-overload solution failed exact power test')
    u=np.bincount(tt,weights=r.x[:nq],minlength=p.T)
    out.update(q=r.x[:nq],qj=tj,qt=tt,compute=u,cycle_margin=-float(r.fun),
               cycle_f=r.x[nq:],cycle_certificate=dual_record(r))
    if -r.fun < -TOL:return dict(status='cycle_shortfall',**out)
    construction=fixed_boundary(p,u)
    if construction['status']!='finite_energy':raise RuntimeError(('oracle construction',construction))
    w=construction['witness'];w.update(q=r.x[:nq],qj=tj,qt=tt)
    return dict(status='finite_energy',witness=w,
                constructed_energy=w['energy'],physical_error=verify(p,w),**out)

def electrical_schedule(p):
    h=import_caps(p)
    if min(h)<-TOL:return dict(status='infeasible')
    K=np.minimum(p.capacity,h+p.power-p.fixed)
    if min(K)<-TOL:return dict(status='infeasible')
    K=np.maximum(K,0.)
    tj,tt,by_job,by_t,bounds=task_indices(p);n=len(tt)
    if not n:return dict(status='optimal',compute=np.zeros(p.T),q=np.array([]),qj=tj,qt=tt)
    eq,ub=Rows(n),Rows(n)
    for j,ids in enumerate(by_job):eq.add([(k,p.dt) for k in ids],p.jobs[j][2])
    for t,ids in enumerate(by_t):ub.add([(k,1.) for k in ids],K[t])
    obj=np.isin(tt,p.events).astype(float)
    r,status=solve_lp(obj,eq,ub,bounds)
    if r is None:return dict(status='infeasible')
    first=float(r.fun)
    ub.add([(k,float(v)) for k,v in enumerate(obj) if v],first+1e-8)
    r,status=solve_lp(tt.astype(float),eq,ub,bounds)
    if r is None:raise RuntimeError('Electrical schedule refinement failed')
    return dict(status='optimal',compute=np.bincount(tt,weights=r.x,minlength=p.T),
                q=r.x,qj=tj,qt=tt,event_allocation=first)

def _audit_stage(p,r,kind):
    # Reconstruct certificate equations from the definition, not the LP builder.
    legal=[(j,t) for j,(a,b,w,v) in enumerate(p.jobs) for t in range(a,min(b,p.T))]
    nq=len(legal);T=p.T;nj=len(p.jobs)
    d=r[kind+'_certificate'];y=np.asarray(d['equality']);z=np.asarray(d['inequality'])
    lo=np.asarray(d['lower']);hi=np.asarray(d['upper'])
    n=nq+(1 if kind=='power' else T);m=T*(2 if kind=='power' else 5)
    if (y.shape,z.shape,lo.shape,hi.shape)!=((nj,),(m,),(n,),(n,)):return np.inf
    if any(not np.all(np.isfinite(a)) for a in [y,z,lo,hi]):return np.inf
    q=np.asarray(r['power_q'] if kind=='power' else r['q'])
    if q.shape!=(nq,) or not np.all(np.isfinite(q)):return np.inf
    h=np.maximum(import_caps(p),0.);rhs=[];station=np.zeros(n);errors=[]
    u=np.zeros(T);work=np.zeros(nj)
    for k,(j,t) in enumerate(legal):
        u[t]+=q[k];work[j]+=q[k]*p.dt
        errors.extend([-q[k],q[k]-p.jobs[j][3]])
        off=t*(2 if kind=='power' else 5)
        station[k]=y[j]*p.dt+z[off]+z[off+1]
        if kind=='cycle':station[k]+=p.eta*z[off+3]+z[off+4]/p.eta
    errors.extend(abs(work-np.array([x[2] for x in p.jobs])))
    if kind=='power':
        rho=r['overload'];x=np.r_[q,rho];obj=np.r_[np.zeros(nq),1.]
        errors.extend([-rho,*list(u-p.capacity),*list(u-rho-h-p.power+p.fixed)])
        station[-1]=-sum(z[1::2])
        for t in range(T):rhs.extend([p.capacity[t],h[t]+p.power-p.fixed[t]])
    else:
        f=np.asarray(r['cycle_f'])
        if f.shape!=(T,) or not np.all(np.isfinite(f)):return np.inf
        if not np.array_equal(r['qj'],[j for j,t in legal]) or not np.array_equal(r['qt'],[t for j,t in legal]):
            return np.inf
        reported=np.asarray(r['compute'])
        if reported.shape!=(T,) or not np.all(np.isfinite(reported)):return np.inf
        errors.extend(abs(reported-u))
        if 'witness' in r:
            w=r['witness']
            for key,expected in [('compute',u),('q',q),('qj',r['qj']),('qt',r['qt'])]:
                a=np.asarray(w[key]);expected=np.asarray(expected)
                if a.shape!=expected.shape or not np.all(np.isfinite(a)):return np.inf
                errors.extend(abs(a-expected))
        x=np.r_[q,f];obj=np.r_[np.zeros(nq),np.full(T,-p.dt)]
        for t in range(T):
            station[nq+t]=sum(z[5*t+2:5*t+5])
            rhs.extend([p.capacity[t],h[t]+p.power-p.fixed[t],p.eta*p.power,
                        p.eta*(h[t]-p.fixed[t]),(h[t]-p.fixed[t])/p.eta])
            errors.extend([u[t]-p.capacity[t],u[t]-h[t]-p.power+p.fixed[t],
                           f[t]-p.eta*p.power,f[t]+p.eta*u[t]-p.eta*(h[t]-p.fixed[t]),
                           f[t]+u[t]/p.eta-(h[t]-p.fixed[t])/p.eta])
        errors.append(abs(np.sum(f)*p.dt-r['cycle_margin']))
        errors.extend(abs(lo[nq:]));errors.extend(abs(hi[nq:]))
    station+=lo+hi
    dual=float(np.dot(y,[j[2] for j in p.jobs])+np.dot(z,rhs))
    dual+=sum(hi[k]*p.jobs[j][3] for k,(j,t) in enumerate(legal))
    if kind=='power':errors.append(abs(hi[-1]))
    errors.extend([np.max(abs(station-obj)),abs(dual-np.dot(obj,x)),
                   np.max(z,initial=0.),np.max(-lo,initial=0.),np.max(hi,initial=0.)])
    return max([0.]+errors)

def audit_boundary(p,r):
    try:
        if r['status']=='negative_import_cap':return 0. if min(import_caps(p))<-TOL else np.inf
        err=_audit_stage(p,r,'power')
        if r['status']=='power_shortfall':
            return max(err,0. if r['overload']>TOL else np.inf)
        err=max(err,_audit_stage(p,r,'cycle'))
        if r['status']=='cycle_shortfall':return max(err,0. if r['cycle_margin'] < -TOL else np.inf)
        if r['status']!='finite_energy' or r['cycle_margin'] < -TOL:return np.inf
        return max(err,physical_error(p,r['witness']))
    except (KeyError,ValueError,IndexError,TypeError):return np.inf
