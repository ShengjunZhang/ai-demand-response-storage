"""Lexicographic call-work priority under the unchanged full physical model."""
import numpy as np

from .phase108_site import Rows
from .phase109_sizing import task_indices, solve_lp, dual_record, dual_residual
from .phase110_boundary import import_caps

LEX = 1e-8
TOL = 2e-5


def classify_gap(value):
    if not np.isfinite(value) or value < -TOL:
        raise ValueError('Invalid gap or reversed optimum ordering')
    return 'positive' if value > TOL else 'no_resolved_gap'


def model(p, kind, event_cap=None):
    if kind not in ['event', 'energy']:
        raise ValueError(kind)
    h = import_caps(p)
    if np.min(h) < -1e-8:
        return None
    h = np.maximum(h, 0.)
    tj, tt, by_job, by_t, bounds = task_indices(p)
    nq, T = len(tt), p.T
    grid = np.arange(nq, nq + T)
    charge, discharge = grid + T, grid + 2*T
    soc = np.arange(nq + 3*T, nq + 4*T + 1)
    energy, n = nq + 4*T + 1, nq + 4*T + 2
    bounds += list(zip(np.zeros(T), h)) + [(0, p.power)]*(2*T) + [(0, None)]*(T+2)
    eq, ub = Rows(n), Rows(n)
    for j, ids in enumerate(by_job):
        eq.add([(k, p.dt) for k in ids], p.jobs[j][2])
    for t in range(T):
        eq.add([(grid[t], 1), (charge[t], -1), (discharge[t], 1)] +
               [(k, -1) for k in by_t[t]], p.fixed[t])
        eq.add([(soc[t+1], 1), (soc[t], -1), (charge[t], -p.eta*p.dt),
                (discharge[t], p.dt/p.eta)], 0)
        ub.add([(charge[t], 1), (discharge[t], 1)], p.power)
        ub.add([(k, 1) for k in by_t[t]], p.capacity[t])
    for k in soc:
        ub.add([(k, 1), (energy, -1)], 0)
    for k in [soc[0], soc[-1]]:
        eq.add([(k, 1), (energy, -p.soc_fraction)], 0)
    calls = np.isin(tt, p.events).astype(float)*p.dt
    if event_cap is not None:
        ub.add([(k, value) for k, value in enumerate(calls) if value], event_cap)
    obj = np.zeros(n)
    if kind == 'energy':
        obj[energy] = 1.
    else:
        obj[:nq] = calls
    return dict(eq=eq, ub=ub, bounds=bounds, obj=obj, qj=tj, qt=tt,
                nq=nq, grid=grid, charge=charge, discharge=discharge, soc=soc, energy=energy)


def solve_stage(p, kind, event_cap=None):
    m = model(p, kind, event_cap)
    if m is None:
        return dict(status='infeasible', reason='reference_import_floor')
    eq, ub, bounds, obj = [m[key] for key in ['eq', 'ub', 'bounds', 'obj']]
    first, status = solve_lp(obj, eq, ub, bounds)
    if first is None:
        return dict(status=status, reason='physical_constraints')
    error, dual_value = dual_residual(first, obj, eq, ub, bounds)
    certificate = dual_record(first)
    ub.add([(k, float(value)) for k, value in enumerate(obj) if value], float(first.fun) + LEX)
    throughput = np.zeros_like(obj)
    throughput[m['charge']] = p.dt
    throughput[m['discharge']] = p.dt
    refined, status = solve_lp(throughput, eq, ub, bounds)
    if refined is None:
        raise RuntimeError('Lexicographic refinement failed')
    x = refined.x
    compute = np.bincount(m['qt'], weights=x[:m['nq']], minlength=p.T)
    out = dict(status='optimal', objective_kind=kind, objective_value=float(first.fun),
               event_cap=event_cap, dual_value=dual_value, dual_residual=error,
               dual_certificate=certificate, stage_x=first.x, x=x,
               q=x[:m['nq']], qj=m['qj'], qt=m['qt'], compute=compute,
               grid=x[m['grid']], charge=x[m['charge']], discharge=x[m['discharge']],
               soc=x[m['soc']], energy=float(x[m['energy']]),
               event_work=float(np.sum(compute[p.events])*p.dt))
    check = audit_stage(p, out)
    if max(error, check) > TOL:
        raise RuntimeError(('stage audit', kind, error, check))
    out['audit_error'] = check
    return out


def compare_priority(p):
    joint = solve_stage(p, 'energy')
    if joint['status'] != 'optimal':
        return dict(joint=joint, minimum=dict(joint), priority=dict(joint))
    minimum = solve_stage(p, 'event')
    if minimum['status'] != 'optimal':
        raise RuntimeError('Identical feasible set changed status')
    priority = solve_stage(p, 'energy', minimum['objective_value'] + LEX)
    if priority['status'] != 'optimal':
        raise RuntimeError('Call optimum lost feasibility')
    classify_gap(priority['objective_value'] - joint['objective_value'])
    return dict(joint=joint, minimum=minimum, priority=priority)


def _audit(p, r):
    # Reconstruct stationarity and physical identities without the LP builder.
    legal = [(j, t) for j, (a, b, _, _) in enumerate(p.jobs) for t in range(a, min(b, p.T))]
    j = np.array([a for a, _ in legal], int)
    t = np.array([b for _, b in legal], int)
    nq, T, nj = len(legal), p.T, len(p.jobs)
    n = nq + 4*T + 2
    if not np.array_equal(j, r['qj']) or not np.array_equal(t, r['qt']):
        return np.inf
    cap = r['event_cap']
    if cap is not None and not np.isfinite(cap):
        return np.inf
    x, x0 = np.asarray(r['x']), np.asarray(r['stage_x'])
    d = r['dual_certificate']
    y, v, lo, hi = [np.asarray(d[key]) for key in ['equality', 'inequality', 'lower', 'upper']]
    shapes = ((n,), (n,), (nj+2*T+2,), (3*T+1+int(cap is not None),), (n,), (n,))
    if any(a.shape != s or not np.isfinite(a).all() for a, s in zip([x, x0, y, v, lo, hi], shapes)):
        return np.inf
    if r['objective_kind'] not in ['event', 'energy']:
        return np.inf
    for key in ['objective_value', 'dual_value', 'energy', 'event_work']:
        if np.asarray(r[key]).ndim != 0 or not np.isfinite(r[key]):
            return np.inf
    h = p.feeder.copy().astype(float)
    h[p.events] = np.minimum(h[p.events], (p.fixed+p.reference())[p.events]-p.response)
    if np.min(h) < -1e-8:
        return np.inf
    h = np.maximum(h, 0.)
    rates = np.array([p.jobs[a][3] for a in j])
    work = np.array([a[2] for a in p.jobs])
    calls = np.isin(t, p.events).astype(float)*p.dt
    obj = np.zeros(n)
    if r['objective_kind'] == 'energy':
        obj[-1] = 1.
    else:
        obj[:nq] = calls
    err = [0., np.max(v, initial=0), np.max(-lo, initial=0), np.max(hi, initial=0),
           np.max(abs(hi[nq+3*T:]), initial=0)]
    for values, physical in [(x0, False), (x, True)]:
        q = values[:nq]
        g, c, z = [values[nq+i*T:nq+(i+1)*T] for i in range(3)]
        s, E = values[nq+3*T:-1], values[-1]
        u = np.bincount(t, weights=q, minlength=T)
        err.extend([-np.min(values), np.max(q-rates, initial=0), np.max(u-p.capacity),
                    np.max(g-h), np.max(c+z-p.power), np.max(s-E),
                    np.max(abs(g-p.fixed-u-c+z)),
                    np.max(abs(np.diff(s)-(p.eta*c-z/p.eta)*p.dt)),
                    abs(s[0]-p.soc_fraction*E), abs(s[-1]-p.soc_fraction*E)])
        if nq:
            err.append(np.max(abs(np.bincount(j, weights=q*p.dt, minlength=nj)-work)))
        if cap is not None:
            err.append(float(calls@q-cap))
        if physical:
            err.extend([np.max(np.minimum(c, z)), float(obj@values-r['objective_value']-LEX)])
            for key, expected in [('q', q), ('compute', u), ('grid', g), ('charge', c),
                                  ('discharge', z), ('soc', s)]:
                a = np.asarray(r[key])
                if a.shape != expected.shape or not np.isfinite(a).all():
                    return np.inf
                err.append(np.max(abs(a-expected), initial=0))
            err.extend([abs(E-r['energy']), abs(float(calls@q)-r['event_work'])])
        else:
            err.append(abs(float(obj@values)-r['objective_value']))
    balance, inventory = y[nj:nj+2*T:2], y[nj+1:nj+2*T:2]
    end = y[-2:]
    inverter, capacity = v[:2*T:2], v[1:2*T:2]
    storage = v[2*T:3*T+1]
    stat = np.zeros(n)
    stat[:nq] = p.dt*y[j]-balance[t]+capacity[t]
    if cap is not None:
        stat[:nq] += v[-1]*calls
    stat[nq:nq+T] = balance
    stat[nq+T:nq+2*T] = -balance-p.eta*p.dt*inventory+inverter
    stat[nq+2*T:nq+3*T] = balance+p.dt/p.eta*inventory+inverter
    stat[nq+3*T:-1] = storage
    stat[nq+3*T:nq+4*T] -= inventory
    stat[nq+3*T+1:nq+4*T+1] += inventory
    stat[nq+3*T] += end[0]
    stat[nq+4*T] += end[1]
    stat[-1] = -np.sum(storage)-p.soc_fraction*np.sum(end)
    stat += lo+hi
    dual = float(y[:nj]@work + balance@p.fixed + np.sum(inverter)*p.power +
                 capacity@p.capacity + hi[:nq]@rates + hi[nq:nq+T]@h +
                 np.sum(hi[nq+T:nq+3*T])*p.power)
    if cap is not None:
        dual += float(v[-1]*cap)
    err.extend([np.max(abs(stat-obj)), abs(dual-r['objective_value']), abs(dual-r['dual_value'])])
    return float(max(err))


def audit_stage(p, r):
    try:
        if r['status'] != 'optimal':
            return np.inf
        return _audit(p, r)
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError):
        return np.inf
