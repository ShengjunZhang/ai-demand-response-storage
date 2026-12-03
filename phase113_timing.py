"""Fixed call-time sensitivity with unchanged workload and physical models."""
from dataclasses import replace

import numpy as np

from .phase109_sizing import size, schedule
from .phase109_audit import battery_dual_error, task_error, task_dual_error
from .phase110_boundary import (electrical_schedule, import_caps, fixed_boundary,
                               boundary, audit_boundary, physical_error)
from .phase111_intervals import capacity_profile
from .phase112_priority import compare_priority, audit_stage, classify_gap, LEX, TOL


def shift_calls(p, start, gap):
    if any(not np.isfinite(v) or int(v) != v or v < 0 for v in [start, gap]):
        raise ValueError('Call start and gap must be nonnegative integer indices')
    start, gap = int(start), int(gap)
    events = [start, start+1, start+2+gap, start+3+gap]
    if events[-1] >= p.T:
        raise ValueError('Calls must be inside the unchanged horizon')
    return replace(p, events=events)


def electrical_problem(p):
    h = import_caps(p)
    return replace(p, capacity=np.maximum(np.minimum(p.capacity, h+p.power-p.fixed), 0.))


def solve_case(p):
    stages = compare_priority(p)
    rigid = size(p, p.reference())
    raw_schedule = electrical_schedule(p)
    raw = dict(status='infeasible', reason='electrical_schedule_infeasible')
    proof = None
    if raw_schedule['status'] == 'optimal':
        raw = size(p, raw_schedule['compute'])
        if raw['status'] == 'optimal':
            raw.update({k: raw_schedule[k] for k in ['q', 'qj', 'qt']})
        if p.jobs:
            weights = np.isin(np.arange(p.T), p.events).astype(float)*p.dt
            proof = schedule(electrical_problem(p), weights)
    failure = boundary(p) if stages['joint']['status'] != 'optimal' else None
    return dict(stages=stages, rigid=rigid, raw=raw, raw_schedule=raw_schedule,
                electrical_proof=proof, infeasibility=failure)


def gap_label(lower, upper):
    if lower > upper+TOL or upper < -TOL:
        raise AssertionError(('invalid gap bounds', lower, upper))
    if lower > TOL:
        return 'positive'
    return 'near_threshold_unresolved' if upper > TOL else 'no_resolved_gap'


def case_metrics(p, r):
    stages = r['stages']
    j, m, v = [stages[k] for k in ['joint', 'minimum', 'priority']]
    raw, rigid, sched = r['raw'], r['rigid'], r['raw_schedule']
    out = dict(status=j['status'], classification='infeasible',
               raw_status=raw['status'], rigid_status=rigid['status'],
               schedule_status=sched['status'],
               raw_failure='none', rigid_failure='none',
               boundary_status='finite_energy', same_call_minimum=False,
               decomposition_available=False, sorting_classification='unavailable')
    fields = ['joint_energy', 'priority_energy', 'rigid_energy', 'electrical_energy',
              'old_call_minimum', 'full_call_minimum', 'call_minimum_change',
              'old_call_work', 'priority_call_work', 'joint_call_work', 'event_cap',
              'priority_gap', 'priority_gap_lower', 'priority_gap_upper',
              'sorting_gap', 'sorting_gap_lower', 'sorting_gap_upper',
              'total_raw_gap', 'decomposition_error', 'old_schedule_cap_violation']
    out.update({key: float('nan') for key in fields})
    for key, w, compute in [('rigid', rigid, p.reference()),
                            ('raw', raw, sched.get('compute'))]:
        if w['status'] == 'optimal':
            out['rigid_energy' if key == 'rigid' else 'electrical_energy'] = w['energy']
        elif compute is not None:
            out[key+'_failure'] = fixed_boundary(p, compute)['status']
        else:
            out[key+'_failure'] = 'electrical_schedule_infeasible'
    if sched['status'] == 'optimal':
        out['old_call_minimum'] = float(sched.get('event_allocation', 0.)*p.dt)
        out['old_call_work'] = float(np.asarray(sched['compute'])[p.events].sum()*p.dt)
    if j['status'] != 'optimal':
        out['boundary_status'] = r['infeasibility']['status']
        assert raw['status'] != 'optimal' and rigid['status'] != 'optimal'
        return out
    assert m['status'] == v['status'] == sched['status'] == 'optimal'
    same = abs(m['objective_value']-out['old_call_minimum']) <= TOL
    assert m['objective_value'] >= out['old_call_minimum']-TOL
    lower, upper = v['dual_value']-j['energy'], v['energy']-j['dual_value']
    delta = v['objective_value']-j['objective_value']
    classify_gap(delta)
    out.update(joint_energy=j['objective_value'], priority_energy=v['objective_value'],
               full_call_minimum=m['objective_value'],
               call_minimum_change=m['objective_value']-out['old_call_minimum'],
               same_call_minimum=same, priority_call_work=v['event_work'],
               joint_call_work=j['event_work'], event_cap=v['event_cap'],
               priority_gap=delta, priority_gap_lower=lower, priority_gap_upper=upper,
               classification=gap_label(lower, upper),
               old_schedule_cap_violation=out['old_call_work']-v['event_cap'])
    if raw['status'] == 'optimal':
        out['total_raw_gap'] = raw['energy']-j['objective_value']
        classify_gap(out['total_raw_gap'])
    if same and raw['status'] == 'optimal':
        sorting = raw['energy']-v['objective_value']
        classify_gap(sorting)
        sl = raw['dual_value']-v['energy']
        su = raw['primal_energy']-v['dual_value']
        out.update(decomposition_available=True, sorting_gap=sorting,
                   sorting_gap_lower=sl, sorting_gap_upper=su,
                   sorting_classification=gap_label(sl, su),
                   decomposition_error=abs(out['total_raw_gap']-sorting-delta))
    return out


def audit_case(p, r):
    errors, capacity_errors = [], []
    stage_count = profile_count = 0
    stages = r['stages']
    if stages['joint']['status'] == 'optimal':
        assert all(w['status'] == 'optimal' for w in stages.values())
        assert abs(stages['priority']['event_cap']-stages['minimum']['objective_value']-LEX) < 1e-12
        for key, w in stages.items():
            errors.append(audit_stage(p, w))
            stage_count += 1
            if key != 'minimum':
                c = capacity_profile(p, np.asarray(w['compute']))
                assert c['status'] == 'optimal'
                capacity_errors.append(abs(c['energy']-w['objective_value']))
                profile_count += 1
    else:
        assert all(w['status'] == 'infeasible' for w in stages.values())
        assert r['infeasibility']['status'] != 'finite_energy'
        errors.append(audit_boundary(p, r['infeasibility']))
    sched = r['raw_schedule']
    if sched['status'] == 'optimal':
        if p.jobs:
            ep = electrical_problem(p)
            weights = np.isin(np.arange(p.T), p.events).astype(float)*p.dt
            proof = r['electrical_proof']
            errors.extend([task_error(ep, sched), task_dual_error(ep, proof, weights),
                           abs(proof['weighted_value']-sched['event_allocation']*p.dt)])
        else:
            errors.append(float(np.max(abs(np.asarray(sched['compute'])))))
    for key, compute in [('raw', sched.get('compute')), ('rigid', p.reference())]:
        w = r[key]
        if w['status'] == 'optimal':
            errors.extend([physical_error(p, w), battery_dual_error(p, w)])
            if key == 'raw' and p.jobs:
                errors.append(task_error(p, w))
            errors.append(float(np.max(abs(np.asarray(w['compute'])-compute))))
            c = capacity_profile(p, np.asarray(w['compute']))
            assert c['status'] == 'optimal'
            capacity_errors.append(abs(c['energy']-w['energy']))
            profile_count += 1
        elif compute is not None:
            assert fixed_boundary(p, compute)['status'] != 'finite_energy'
    metrics = case_metrics(p, r)
    if metrics['decomposition_available']:
        errors.extend([metrics['decomposition_error'], metrics['old_schedule_cap_violation']])
    maximum = max([0.]+errors+capacity_errors)
    assert np.isfinite(maximum) and maximum <= TOL, maximum
    return dict(max_error=maximum, max_capacity_error=max([0.]+capacity_errors),
                stages=stage_count, profiles=profile_count)
