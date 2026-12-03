"""Independent task accounting and dual identities, without solver matrices."""
import numpy as np

def task_error(p,r):
    if not _finite_fields(r,['q','qj','qt','compute']):return np.inf
    q=np.asarray(r['q']);j=np.asarray(r['qj'],int);t=np.asarray(r['qt'],int)
    if not np.array_equal(j,r['qj']) or not np.array_equal(t,r['qt']):return np.inf
    if len(q)==0 or not(len(q)==len(j)==len(t)):return np.inf
    if np.any(j<0) or np.any(j>=len(p.jobs)) or np.any(t<0) or np.any(t>=p.T):return np.inf
    u=np.asarray(r['compute'])
    if u.shape!=(p.T,):return np.inf
    err=[-float(min(q)),float(np.max(abs(np.bincount(t,weights=q,minlength=p.T)-u))),
         float(np.max(u-p.capacity)),float(np.max(abs(np.bincount(j,weights=q*p.dt,minlength=len(p.jobs))-
             np.array([x[2] for x in p.jobs]))))]
    if len(set(zip(j,t)))!=len(q):return np.inf
    for val,jj,tt in zip(q,j,t):
        a,b,w,v=p.jobs[jj]
        if not a<=tt<b:return np.inf
        err.append(val-v)
    return max(err)

def _finite_fields(r,keys):
    try:
        return all(np.asarray(r[k]).ndim<=1 and np.isfinite(np.asarray(r[k],float)).all() for k in keys)
    except (KeyError,TypeError,ValueError):return False

def _dual(r):
    keys=['equality','inequality','lower','upper'];d=r.get('dual_certificate',{})
    if not _finite_fields(d,keys):return None
    arrays=[np.asarray(d[k],float) for k in keys]
    return arrays if all(a.ndim==1 for a in arrays) else None

def _signs(v,lo,hi):
    return max(float(np.max(v,initial=0)),float(np.max(-lo,initial=0)),float(np.max(hi,initial=0)))

def battery_dual_error(p,r):
    """Reconstruct the fixed-compute LP's dual using physical balance identities."""
    dual=_dual(r);T=p.T
    if dual is None or not _finite_fields(r,['compute','energy','lambda']):return np.inf
    y,v,lo,hi=dual
    if len(y)!=2*T+2 or len(v)!=2*T+1 or len(lo)!=4*T+2 or len(hi)!=4*T+2:return np.inf
    if np.asarray(r['compute']).shape!=(T,) or np.asarray(r['lambda']).shape!=(T,):return np.inf
    balance=y[:2*T:2];inventory=y[1:2*T:2];end=y[-2:]
    inverter=v[:T];storage=v[T:]
    stat=np.zeros(4*T+2)
    stat[:T]=balance
    stat[T:2*T]=-balance-p.eta*p.dt*inventory+inverter
    stat[2*T:3*T]=balance+p.dt/p.eta*inventory+inverter
    stat[3*T:4*T+1]=storage
    stat[3*T:4*T]-=inventory
    stat[3*T+1:4*T+1]+=inventory
    stat[3*T]+=end[0];stat[4*T]+=end[1]
    stat[-1]=-sum(storage)-p.soc_fraction*sum(end)
    stat+=lo+hi
    objective=np.zeros_like(stat);objective[-1]=1
    caps=p.feeder.copy();caps[p.events]=np.minimum(caps[p.events],(p.fixed+p.reference())[p.events]-p.response)
    dual_value=float(balance@(p.fixed+np.asarray(r['compute']))+sum(inverter)*p.power+
                     hi[:T]@caps+sum(hi[T:3*T])*p.power)
    return max(_signs(v,lo,hi),float(np.max(abs(stat-objective))),
               float(np.max(abs(hi[3*T:]))),abs(dual_value-r['energy']),
               float(np.max(abs(balance-np.asarray(r['lambda'])))))

def task_dual_error(p,r,weights):
    dual=_dual(r)
    if dual is None or not _finite_fields(r,['weighted_value']):return np.inf
    primal_error=task_error(p,r)
    if not np.isfinite(primal_error):return np.inf
    weights=np.asarray(weights,float)
    if weights.shape!=(p.T,) or not np.isfinite(weights).all():return np.inf
    y,v,lo,hi=dual;j=np.asarray(r['qj'],int);t=np.asarray(r['qt'],int)
    if len(y)!=len(p.jobs) or len(v)!=p.T or len(lo)!=len(j) or len(hi)!=len(j):return np.inf
    expected={(jj,tt) for jj,(a,b,_,_) in enumerate(p.jobs) for tt in range(a,min(b,p.T))}
    if set(zip(j,t))!=expected:return np.inf
    rates=np.array([p.jobs[x][3] for x in j]);work=np.array([x[2] for x in p.jobs])
    stat=p.dt*y[j]+v[t]+lo+hi
    dual_value=float(y@work+v@p.capacity+hi@rates)
    primal_value=float(np.asarray(weights)@np.asarray(r['compute']))
    return max(_signs(v,lo,hi),float(np.max(abs(stat-np.asarray(weights)[t]))),
               abs(dual_value-primal_value),abs(dual_value-r['weighted_value']),primal_error)
