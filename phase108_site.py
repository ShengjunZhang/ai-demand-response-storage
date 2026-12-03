"""Continuous-inventory, equal-work site LP; units are GPU-equivalent power/hours."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack


@dataclass
class Site:
    jobs: list  # release slot, exclusive deadline slot, GPU-hours, max GPUs
    T: int
    capacity: float
    feeder: float
    energy: float = 0.
    power: float = 0.
    eta: float = .95
    soc_fraction: float = .5
    idle: float = 0.
    dt: float = 1.
    reference: object = None

    def baseline(self):
        if self.reference is not None:
            return np.array(self.reference, dtype=float).copy()
        out = np.zeros(self.T)
        for release, deadline, work, rate in self.jobs:
            left = work
            for t in range(release, self.T):
                use = min(rate, left / self.dt)
                out[t] += use
                left -= use * self.dt
                if left < 1e-10:
                    break
        return out


class Rows:
    def __init__(self, n):
        self.n, self.i, self.j, self.v, self.b = n, [], [], [], []

    def add(self, entries, rhs):
        row = len(self.b)
        for col, value in entries:
            self.i.append(row); self.j.append(col); self.v.append(value)
        self.b.append(rhs)

    def matrix(self):
        return coo_matrix((self.v, (self.i, self.j)), shape=(len(self.b), self.n)).tocsr()


def solve(site, events, flexible=True):
    T, dt = site.T, site.dt
    qt, qj, bounds, fixed = [], [], [], []
    by_time = [[] for _ in range(T)]
    by_job = [[] for _ in site.jobs]
    for j, (release, deadline, work, rate) in enumerate(site.jobs):
        left = work
        for t in range(release, min(deadline, T)):
            k = len(qt)
            qt.append(t); qj.append(j)
            by_time[t].append(k); by_job[j].append(k)
            use = min(rate, max(0., left / dt)); left -= use * dt
            fixed.append(use)
            bounds.append((0., rate) if flexible else (use, use))
    nq = len(qt)
    grid = np.arange(nq, nq + T)
    charge = grid + T
    discharge = charge + T
    soc = np.arange(nq + 3 * T, nq + 4 * T + 1)
    relief = nq + 4 * T + 1
    n = relief + 1
    base = site.baseline() + site.idle
    bounds += [(0., site.feeder)] * T + [(0., site.power)] * (2 * T)
    bounds += [(0., site.energy)] * (T + 1)
    bounds += [(0., float(np.min(base[events])))]
    bounds[soc[0]] = bounds[soc[-1]] = (site.energy * site.soc_fraction,) * 2
    eq, ub = Rows(n), Rows(n)
    for j, indices in enumerate(by_job):
        eq.add([(k, dt) for k in indices], site.jobs[j][2])
    for t in range(T):
        eq.add([(grid[t], 1), (charge[t], -1), (discharge[t], 1)]
               + [(k, -1) for k in by_time[t]], site.idle)
        eq.add([(soc[t+1], 1), (soc[t], -1), (charge[t], -site.eta * dt),
                (discharge[t], dt / site.eta)], 0.)
        ub.add([(k, 1) for k in by_time[t]], site.capacity)
        ub.add([(charge[t], 1), (discharge[t], 1)], site.power)
    for t in events:
        ub.add([(grid[t], 1), (relief, 1)], base[t])
    ae, au = eq.matrix(), ub.matrix()
    be, bu = np.array(eq.b), np.array(ub.b)
    objective = np.zeros(n); objective[relief] = -1.
    options = dict(primal_feasibility_tolerance=1e-7, dual_feasibility_tolerance=1e-7, time_limit=90)
    result = linprog(objective, A_ub=au, b_ub=bu, A_eq=ae, b_eq=be,
                     bounds=bounds, method="highs-ds", options=options)
    if not result.success:
        return dict(status="infeasible" if result.status == 2 else "solver_failure",
                    solver_message=result.message)
    optimum = float(result.x[relief])
    # A secondary objective removes pointless cycling without trading away relief.
    bounds[relief] = (max(0., optimum - 1e-8), optimum)
    objective[:] = 0.; objective[charge] = dt; objective[discharge] = dt
    result2 = linprog(objective, A_ub=au, b_ub=bu, A_eq=ae, b_eq=be,
                      bounds=bounds, method="highs-ds", options=options)
    if not result2.success:
        raise RuntimeError(result2.message)
    x = result2.x
    compute = np.bincount(qt, weights=x[:nq], minlength=T)
    out = dict(status="optimal", relief=float(x[relief]), optimum=optimum,
               compute=compute, grid=x[grid], charge=x[charge], discharge=x[discharge], soc=x[soc],
               q=x[:nq], qt=np.array(qt), qj=np.array(qj),
               baseline=base, work=float(sum(job[2] for job in site.jobs)), flexible=flexible,
               energy_overhead=float(np.sum(x[grid] - base) * dt),
               max_simultaneous=float(np.max(np.minimum(x[charge], x[discharge]))))
    residual = check(site, events, out)
    if residual > 2e-5 or out["max_simultaneous"] > 2e-5:
        raise RuntimeError(f"Independent solution check failed: {residual}")
    out["check_residual"] = residual
    return out


def check(site, events, r):
    """Reconstruct physical constraints independently of LP matrix rows."""
    q, qt, qj = np.asarray(r["q"]), np.asarray(r["qt"]), np.asarray(r["qj"])
    comp = np.bincount(qt, weights=q, minlength=site.T)
    completed = np.bincount(qj, weights=q * site.dt, minlength=len(site.jobs))
    errs = [np.max(np.abs(completed - np.array([j[2] for j in site.jobs]))),
            np.max(np.abs(comp - r["compute"])),
            np.max(np.abs(r["grid"] - site.idle - comp - r["charge"] + r["discharge"])),
            np.max(np.abs(np.diff(r["soc"]) - site.dt * (site.eta * r["charge"] - r["discharge"] / site.eta))),
            abs(r["soc"][0] - site.energy * site.soc_fraction),
            abs(r["soc"][-1] - site.energy * site.soc_fraction),
            np.max(comp - site.capacity), np.max(r["grid"] - site.feeder),
            np.max(r["charge"] + r["discharge"] - site.power),
            np.max(r["soc"] - site.energy),
            np.max(r["grid"][events] + r["relief"] - site.baseline()[events] - site.idle)]
    for arr in (q, r["grid"], r["charge"], r["discharge"], r["soc"]):
        errs.append(float(-np.min(arr, initial=0.)))
    for k, (j, t) in enumerate(zip(qj, qt)):
        release, deadline, work, rate = site.jobs[j]
        errs.append(q[k] - rate)
        if not release <= t < deadline:
            errs.append(abs(q[k]))
        if not r.get("flexible", True):
            expected = min(rate, max(0., work / site.dt - rate * (t-release)))
            errs.append(abs(q[k] - expected))
    return float(max(errs))


def recovery_identity(site, r):
    """Equal terminal work/SOC implies net extra imports equal conversion loss."""
    loss = (1 - site.eta**2) * np.sum(r["charge"]) * site.dt
    work_change = sum(j[2] for j in site.jobs) - np.sum(site.baseline()) * site.dt
    return float(np.sum(r["grid"] - r["baseline"]) * site.dt - loss - work_change)


def edf_greedy(site, events, relief):
    """Causal EDF execution with event power cap and surplus-only greedy charging."""
    base, T, dt = site.baseline() + site.idle, site.T, site.dt
    event = set(events)
    remaining = np.array([j[2] for j in site.jobs], float)
    state = site.energy * site.soc_fraction
    history = []
    for t in range(T):
        limit = base[t] - relief if t in event else site.feeder
        available = limit - site.idle
        active = sorted((j for j, x in enumerate(site.jobs) if x[0] <= t < x[1] and remaining[j] > 1e-8),
                        key=lambda j: (site.jobs[j][1], j))
        # Mandatory per-job work now avoids delay beyond its own rate limit.
        mandatory = sum(max(0., remaining[j] - site.jobs[j][3] * dt * (site.jobs[j][1] - t - 1)) / dt for j in active)
        dis = min(site.power, state * site.eta / dt, max(0., mandatory - available)) if t in event else 0.
        budget = min(site.capacity, available + dis)
        if budget < -1e-7:
            return False
        compute = 0.
        for j in active:
            use = min(site.jobs[j][3], remaining[j] / dt, max(0., budget - compute))
            remaining[j] -= use * dt; compute += use
        state -= dis * dt / site.eta
        ch = min(site.power, (site.energy - state) / site.eta / dt,
                 max(0., limit - site.idle - compute)) if t not in event else 0.
        state += ch * site.eta * dt
        if site.idle + compute + ch - dis > limit + 1e-7:
            return False
        history.append((compute, state, ch, dis))
        if any(remaining[j] > 1e-6 for j, job in enumerate(site.jobs) if job[1] <= t + 1):
            return False
    # Greedy may finish above the initial target; this is not borrowing terminal energy.
    return max(remaining, default=0.) < 1e-6 and state + 1e-6 >= site.energy * site.soc_fraction


def edf_offer(site, events, upper):
    if not edf_greedy(site, events, 0.):
        return None
    lo, hi = 0., upper
    for _ in range(18):
        mid = (lo + hi) / 2
        if edf_greedy(site, events, mid): lo = mid
        else: hi = mid
    return lo
