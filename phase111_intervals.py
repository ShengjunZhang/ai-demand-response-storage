"""Contiguous-interval battery sizing for a fixed computing profile."""
import numpy as np
from .phase110_boundary import import_caps,physical_error,TOL


def interval_pressure(increment,window):
    return -float(np.sum(increment[window['start']:window['end']]))/window['factor']


def mandatory_work(p,start,end):
    """Rate-based lower bound on task work that must execute inside [start,end)."""
    total=0.
    for a,b,w,v in p.jobs:
        b=min(b,p.T)
        inside=max(0,min(b,end)-max(a,start))
        outside=b-a-inside
        total+=max(0.,w-v*p.dt*outside)
    return total


def capacity_profile(p,compute):
    u=np.asarray(compute,float)
    if u.shape!=(p.T,) or not np.isfinite(u).all() or np.min(u)<-TOL:
        raise ValueError('Finite, nonnegative compute vector of horizon length required')
    if np.max(u-p.capacity)>TOL:raise ValueError('Compute exceeds resource capacity')
    for arr in [p.fixed,p.feeder,p.capacity]:
        if np.asarray(arr).shape!=(p.T,) or not np.isfinite(arr).all():
            raise ValueError('Finite profile arrays required')
    if not np.isfinite([p.power,p.dt,p.eta,p.soc_fraction,p.response]).all():
        raise ValueError('Finite parameters required')
    h=import_caps(p)
    if np.min(h)<-TOL:return dict(status='negative_import_cap')
    h=np.maximum(h,0.)
    headroom=h-p.fixed-u
    if np.min(headroom+p.power)<-TOL:return dict(status='power_shortfall')
    f=np.minimum(np.minimum(p.eta*p.power,p.eta*headroom),headroom/p.eta)*p.dt
    F=np.r_[0.,np.cumsum(f)]
    if F[-1]<-TOL:return dict(status='cycle_shortfall',cycle_margin=float(F[-1]))
    alpha=p.soc_fraction
    classes={k:dict(kind=k,value=0.,start=0,end=0,factor=factor)
             for k,factor in [('internal',1.),('prefix',alpha),('suffix',1-alpha)]}
    top=0;max_prefix=0.
    for end in range(1,p.T+1):
        value=max_prefix-F[end]
        if value>classes['internal']['value']+1e-9:
            classes['internal'].update(value=float(value),start=top,end=end)
        if F[end]>max_prefix+1e-9:top=end;max_prefix=F[end]
        value=-F[end]/alpha
        if value>classes['prefix']['value']+1e-9:
            classes['prefix'].update(value=float(value),end=end)
    for start in range(p.T):
        value=(F[start]-F[-1])/(1-alpha)
        if value>classes['suffix']['value']+1e-9:
            classes['suffix'].update(value=float(value),start=start,end=p.T)
    window=classes['internal'].copy()
    for name in ['prefix','suffix']:
        if classes[name]['value']>window['value']+1e-9:window=classes[name].copy()
    E=window['value']
    # Reachable SOC intervals give a non-simultaneous primal certificate.
    lower=np.zeros(p.T+1);upper=np.zeros(p.T+1)
    lower[0]=upper[0]=alpha*E
    minimum=np.minimum(f,0.)
    for t in range(p.T):
        lower[t+1]=max(0.,lower[t]+minimum[t])
        upper[t+1]=min(E,upper[t]+f[t])
    soc=np.zeros(p.T+1);soc[-1]=alpha*E
    for t in range(p.T-1,-1,-1):
        soc[t]=min(upper[t],soc[t+1]-minimum[t])
    inc=np.diff(soc)
    c=np.maximum(inc,0.)/(p.eta*p.dt)
    z=np.maximum(-inc,0.)*p.eta/p.dt
    witness=dict(status='optimal',energy=E,compute=u,grid=p.fixed+u+c-z,
                 charge=c,discharge=z,soc=soc)
    err=physical_error(p,witness)
    if err>TOL:raise RuntimeError(('interval construction',err))
    return dict(status='optimal',energy=E,window=window,class_bounds=classes,
                increment=f,cycle_margin=float(F[-1]),witness=witness,
                physical_error=err)
