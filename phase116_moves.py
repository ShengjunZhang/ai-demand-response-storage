"""One budgeted task-movement step, using only current capacity-limiting windows."""
import numpy as np

from .phase108_site import Rows
from .phase109_sizing import solve_lp, task_indices
from .phase110_boundary import TOL, import_caps

BUDGET = 1.0
TIE_TOL = 1e-7


def active_windows(p, u):
    u = np.asarray(u, float)
    h = import_caps(p)
    head = h - p.fixed - u
    if (u.shape != (p.T,) or not np.isfinite(u).all() or min(h) < -TOL
            or min(u) < -TOL or max(u-p.capacity) > TOL or min(head) < -p.power-TOL):
        raise ValueError('Profile outside import, inverter or compute limits')
    f = np.r_[0., np.cumsum(np.minimum.reduce([np.full(p.T, p.eta*p.power),
                    p.eta*head, head/p.eta])*p.dt)]
    if f[-1] < -TOL:
        raise ValueError('Cyclic inventory cannot be restored')
    i, j = np.triu_indices(p.T+1, 1)
    i = np.r_[i, np.zeros(p.T, int), np.arange(p.T)]
    j = np.r_[j, np.arange(1, p.T+1), np.full(p.T, p.T)]
    factors = np.r_[np.ones(len(i)-2*p.T), np.full(p.T,p.soc_fraction),
                    np.full(p.T,1-p.soc_fraction)]
    pressure = (f[i]-f[j])/factors
    e = max(0., float(max(pressure)))
    if e <= TOL:
        return e, []
    hit = np.flatnonzero(pressure >= e-TIE_TOL)
    return e, [(int(i[k]), int(j[k]), float(factors[k])) for k in hit]


def _ledger(q, trial, tj, tt, dt):
    moves = []
    for j in np.unique(tj[np.abs(q-trial)>1e-10]):
        ids = np.flatnonzero(tj==j)
        diff = (trial[ids]-q[ids])*dt
        src = [[int(tt[k]), -v] for k,v in zip(ids,diff) if v < -1e-11]
        dst = [[int(tt[k]), v] for k,v in zip(ids,diff) if v > 1e-11]
        i = b = 0
        while i < len(src) and b < len(dst):
            w = min(src[i][1], dst[b][1])
            moves.append([int(j),src[i][0],dst[b][0],float(w)])
            src[i][1] -= w
            dst[b][1] -= w
            i += int(src[i][1] <= 1e-11)
            b += int(dst[b][1] <= 1e-11)
    return moves


def apply_moves(p, q, moves):
    """Apply the portable (job, from-hour, to-hour, work) ledger to the baseline."""
    tj, tt, _, _, limits = task_indices(p)
    index = {(int(j),int(t)):k for k,(j,t) in enumerate(zip(tj,tt))}
    out = np.array(q,float,copy=True)
    for j,a,b,w in moves:
        if (j,a) not in index or (j,b) not in index or a==b or not np.isfinite(w) or w<=0:
            raise ValueError('Invalid task transfer')
        out[index[j,a]] -= w/p.dt
        out[index[j,b]] += w/p.dt
    if np.any(out < -TOL) or np.any(out > np.asarray([v for _,v in limits])+TOL):
        raise ValueError('Individual rate limit violated')
    return out


def propose(p, q, keep_calls):
    tj, tt, byjob, byt, qb = task_indices(p)
    q = np.asarray(q,float)
    if q.shape != tt.shape or not np.isfinite(q).all():
        raise ValueError('Invalid baseline allocations')
    work = np.bincount(tj,weights=q*p.dt,minlength=len(p.jobs))
    rates = np.array([v for _,v in qb])
    if (np.any(abs(work-[x[2] for x in p.jobs])>TOL) or np.any(q < -TOL)
            or np.any(q-rates>TOL)):
        raise ValueError('Baseline violates task requirements')
    u = np.bincount(tt,weights=q,minlength=p.T)
    e,wins = active_windows(p,u)
    base = dict(before=e,after=e,status='no_move',moves=[],call_change=0.,
                active_count=len(wins),step=0.,reason='no_resolved_active_relief')
    if e <= TOL:
        return dict(base,reason='zero_initial_capacity')
    # F is a cumulative lower estimate of attainable inventory increments.
    # Only baseline co-limiting windows enter the objective; no joint answer is used.
    n = len(q)
    F = np.arange(p.T+1)+2*n
    z = int(F[-1]+1)
    bounds = qb+[(0,None)]*n+[(0,0)]+[(None,None)]*(p.T-1)+[(0,None),(0,e+TOL)]
    eq,ub = Rows(z+1),Rows(z+1)
    h = import_caps(p)-p.fixed
    for j,ids in enumerate(byjob):
        eq.add([(k,p.dt) for k in ids],p.jobs[j][2])
    for k,val in enumerate(q):
        ub.add([(k,1.),(n+k,-1.)],val)
    ub.add([(n+k,p.dt) for k in range(n)],BUDGET)
    calls = np.isin(tt,p.events)
    if keep_calls:
        ub.add([(k,p.dt) for k in np.flatnonzero(calls)],sum(q[calls])*p.dt)
    for t,ids in enumerate(byt):
        ub.add([(k,1.) for k in ids],min(p.capacity[t],h[t]+p.power))
        delta = [(F[t+1],1.),(F[t],-1.)]
        ub.add(delta,p.dt*p.eta*p.power)
        for scale in (p.dt*p.eta,p.dt/p.eta):
            ub.add(delta+[(k,scale) for k in ids],scale*h[t])
    for i,j,beta in wins:
        ub.add([(F[i],1.),(F[j],-1.),(z,-beta)],0.)
    obj = np.zeros(z+1)
    obj[z] = 1.
    r,_ = solve_lp(obj,eq,ub,bounds)
    if r is None:
        raise RuntimeError('Baseline should be feasible for move LP')
    if e-r.fun <= TOL:
        return base
    bounds[z] = (0,r.fun+1e-8)
    obj[z] = 0.
    obj[n:2*n] = p.dt
    r,_ = solve_lp(obj,eq,ub,bounds)
    if r is None:
        raise RuntimeError('Movement refinement failed')
    for k in range(25):
        step = 2.**-k
        trial = q+step*(r.x[:n]-q)
        ledger = _ledger(q,trial,tj,tt,p.dt)
        actual = apply_moves(p,q,ledger)
        if np.max(abs(actual-trial),initial=0.)>TOL:
            raise RuntimeError('Incomplete movement ledger')
        v = np.bincount(tt,weights=actual,minlength=p.T)
        new_e,_ = active_windows(p,v)
        delta_w = float(sum((v-u)[p.events])*p.dt)
        if e-new_e>TOL:
            if (keep_calls and delta_w>TOL) or sum(m[3] for m in ledger)>BUDGET+TOL:
                raise RuntimeError('Movement or call budget violated')
            return dict(base,after=new_e,call_change=delta_w,moves=ledger,step=step,
                        status='move',reason='all_window_decrease')
    return dict(base,reason='no_resolved_full_horizon_decrease')
