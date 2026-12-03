"""Release-by-release comparison with fixed hardware and declared job sizes."""
from collections import defaultdict
from dataclasses import dataclass


TOL = 2e-5
MODES = ('call_first', 'recharge_aware')


@dataclass(frozen=True)
class Config:
    horizon: int
    feeder: float
    compute: float
    power: float
    energy: float
    response: float
    calls: tuple
    eta: float = .95


@dataclass(frozen=True)
class Job:
    name: str
    a: int
    d: int
    w: float
    v: float


def replay(c, observations, mode):
    if mode not in MODES:
        raise ValueError(mode)
    trace, ledger, live, shadow = [], [], {}, {}
    soc = c.energy / 2
    for t, (fixed, arrivals) in enumerate(observations):
        for j in arrivals:
            if j.a != t or not (0 <= t < j.d <= c.horizon and j.v > 0 and j.w > 0):
                raise ValueError('Invalid job on release')
            live[j] = shadow[j] = j.w
        reference = fixed + sum(min(j.v, w) for j, w in shadow.items())
        shadow = {j:w-j.v for j,w in shadow.items() if w>j.v}
        cap = min(c.feeder,reference-c.response) if t in c.calls else c.feeder
        target = c.energy if t <= max(c.calls) else c.energy / 2
        discharge_limit = min(c.power, soc*c.eta)
        charge_room = min(c.power, max(0., target-soc)/c.eta)
        budget = max(0., min(c.compute-fixed, cap-fixed+discharge_limit))
        active = sorted((j for j in live if j.d>t), key=lambda j:(j.d,j.name))
        allocation = {}
        for j in active:
            required = max(0.,live[j]-(j.d-1-t)*j.v)
            q = min(required, j.v, live[j], budget)
            allocation[j] = q
            budget -= q
        mandatory = sum(allocation.values())
        if mode == 'call_first' and t in c.calls:
            budget = 0.
        elif mode == 'recharge_aware':
            budget = min(budget, max(0.,cap-fixed-charge_room-mandatory))
        for j in active:
            q = min(j.v-allocation[j], live[j]-allocation[j], budget)
            allocation[j] += q
            budget -= q
        for j,q in allocation.items():
            if q > 0:
                ledger.append(dict(hour=t,job=j.name,work=q))
                live[j] -= q
        live = {j:w for j,w in live.items() if w>1e-12 and j.d>t+1}
        work = sum(allocation.values())
        load = fixed+work
        z = min(discharge_limit, load, max(0.,load-cap,(soc-target)*c.eta))
        charge = min(charge_room,max(0.,cap-load)) if z == 0 else 0.
        nxt = soc+charge*c.eta-z/c.eta
        trace.append(dict(hour=t,fixed=fixed,ref=reference,cap=cap,work=work,
                          grid=load+charge-z,charge=charge,discharge=z,soc0=soc,soc1=nxt))
        soc = nxt
    if len(trace) != c.horizon:
        raise ValueError('Observation stream length differs from registered horizon')
    return trace,ledger


def score(c, jobs, fixed, trace, ledger):
    """Rebuild work and reference from source jobs, not controller summaries."""
    by_id = {j.name:j for j in jobs}
    if len(by_id)!=len(jobs) or len(fixed)!=c.horizon or len(trace)!=c.horizon:
        raise ValueError('Invalid input or incomplete trajectory')
    by_job, by_hour = defaultdict(float), defaultdict(float)
    job_hour = defaultdict(float)
    for row in ledger:
        t,q,name = row['hour'],row['work'],row['job']
        j = by_id[name]
        job_hour[name,t] += q
        if not j.a<=t<j.d or q<0 or job_hour[name,t]>j.v+TOL:
            raise ValueError('Job release, deadline or rate violated in ledger')
        by_job[name] += q
        by_hour[t] += q
    if any(by_job[j.name]>j.w+TOL for j in jobs):
        raise ValueError('Work created')
    remaining = [max(0.,j.w-by_job[j.name]) for j in jobs]
    soc = c.energy/2
    breach,excess,proc = [],[],[]
    for t,r in enumerate(trace):
        f = float(fixed[t]); w = by_hour[t]
        ref = f+sum(min(j.v,max(0.,j.w-(t-j.a)*j.v)) for j in jobs if j.a<=t<j.d)
        cap = min(c.feeder,ref-c.response) if t in c.calls else c.feeder
        g,x,z = r['grid'],r['charge'],r['discharge']
        nxt = soc+c.eta*x-z/c.eta
        err = max(abs(r['hour']-t),abs(w-r['work']),abs(r['fixed']-f),abs(ref-r['ref']),
                  abs(cap-r['cap']),abs(g-f-w-x+z),abs(r['soc0']-soc),
                  abs(r['soc1']-nxt),-min(g,x,z,nxt),min(x,z),x+z-c.power,nxt-c.energy)
        if err>TOL:
            raise ValueError(f'Physical ledger mismatch at hour {t}: {err}')
        soc=nxt
        breach.append(max(0.,g-c.feeder))
        proc.append(max(0.,f+w-c.compute))
        if t in c.calls:
            excess.append(max(0.,g-cap))
    missed=sum(remaining); terminal=abs(soc-c.energy/2)
    return dict(pass_all=max(missed,max(breach),max(proc),max(excess),terminal)<=TOL,
                missed_work=missed,missed_jobs=sum(x>TOL for x in remaining),
                call_excess_peak=max(excess),call_excess_sum=sum(excess),
                breached_call_hours=sum(x>TOL for x in excess),feeder_excess_peak=max(breach),
                compute_excess_peak=max(proc),terminal_error=terminal)
