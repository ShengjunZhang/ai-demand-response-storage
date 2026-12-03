"""Freeze one-step proposals first; score the frozen ledgers in a separate invocation."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_phase109 import build
from transition_assets.phase109_sizing import task_indices
from transition_assets.phase110_boundary import TOL, electrical_schedule, import_caps
from transition_assets.phase116_moves import BUDGET, active_windows, propose

WEEKS = tuple(range(2,9))
PARAM = dict(slack=2,response=.10,power=.25,gap=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put_json(path, data):
    with path.open('x',encoding='utf-8') as out:
        json.dump(data,out,indent=1,allow_nan=False)
        out.write('\n')


def put_csv(path,rows,keys):
    with path.open('x',newline='',encoding='utf-8') as out:
        w = csv.DictWriter(out,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def data_paths(week):
    return [ROOT/f'data/processed/phase109/week_{week}_{s}.csv' for s in ('jobs','fixed')]


def freeze(folder):
    folder.mkdir(parents=True,exist_ok=False)
    inputs = {str(p.relative_to(ROOT)):digest(p) for week in WEEKS for p in data_paths(week)}
    records,ledgers = [],[]
    for week in WEEKS:
        p,_ = build(week,**PARAM)
        w = electrical_schedule(p)
        rec = dict(week=week,baseline_status=w['status'],modes={})
        records.append(rec)
        if w['status']!='optimal':
            rec['reason'] = ('negative_import_cap' if min(import_caps(p)) < -TOL
                             else 'power_envelope_or_task_infeasible')
            continue
        q = w['q']
        rec['baseline_allocations'] = q.tolist()
        try:
            energy,windows = active_windows(p,w['compute'])
        except ValueError as exc:
            rec.update(baseline_status='profile_infeasible',reason=str(exc))
            continue
        rec.update(baseline_energy=energy,limiting_windows=windows,
                   baseline_call_work=float(sum(w['compute'][p.events])*p.dt))
        names = pd.read_csv(data_paths(week)[0]).job_name.tolist()
        for mode in ('fixed_call_work','free_call_work'):
            decision = propose(p,q,mode=='fixed_call_work')
            rec['modes'][mode] = decision
            for job,a,b,work in decision['moves']:
                ledgers.append(dict(week=week,mode=mode,job_index=job,job_name=names[job],
                                    from_hour=a,to_hour=b,work_gpu_hours=work))
        print('proposed',week,flush=True)
    put_json(folder/'proposals.json',dict(weeks=WEEKS,parameters=PARAM,call_start=72,
        single_step_work_budget=BUDGET,input_hashes=inputs,records=records,
        environment=dict(python=platform.python_version(),numpy=np.__version__,
                         pandas=pd.__version__,scipy=scipy.__version__)))
    put_csv(folder/'task_moves.csv',ledgers,
            ['week','mode','job_index','job_name','from_hour','to_hour','work_gpu_hours'])
    put_json(folder/'frozen.json',{name:digest(folder/name) for name in
        ('proposals.json','task_moves.csv')})


def check_fixed(p,q0,moves):
    from transition_assets.phase109_sizing import size,verify
    tj,tt,_,_,_ = task_indices(p)
    q = np.asarray(q0,float).copy()
    idx = {(int(j),int(t)):k for k,(j,t) in enumerate(zip(tj,tt))}
    for j,a,b,work in moves:
        assert j >= 0 and work>0 and a!=b and (j,a) in idx and (j,b) in idx
        q[idx[j,a]] -= work/p.dt
        q[idx[j,b]] += work/p.dt
    u = np.bincount(tt,weights=q,minlength=p.T)
    sized = size(p,u)
    assert sized['status']=='optimal'
    residual = max(sized['dual_residual'],verify(p,dict(sized,q=q,qj=tj,qt=tt)))
    assert residual <= TOL
    return sized['energy'],float(sum(u[p.events])*p.dt),residual


def score(folder):
    from transition_assets.phase112_priority import compare_priority
    hashes = json.loads((folder/'frozen.json').read_text())
    assert all(digest(folder/n)==value for n,value in hashes.items())
    preds = json.loads((folder/'proposals.json').read_text())
    assert list(WEEKS)==preds['weeks'] and PARAM==preds['parameters']
    assert [r['week'] for r in preds['records']]==list(WEEKS)
    assert all(digest(ROOT/n)==h for n,h in preds['input_hashes'].items())
    # This is the first read of stored optimums. No oracle enters freeze().
    archive = pd.read_csv(ROOT/'outputs/phase112/run1/configurations.csv')
    sel = archive[(archive.slack==PARAM['slack'])&(archive.gap==PARAM['gap'])&
                  (archive.response_fraction==PARAM['response'])&(archive.power_fraction==PARAM['power'])]
    assert len(sel)==7 and len(set(sel.week))==7
    with (folder/'task_moves.csv').open(encoding='utf-8') as stream:
        expanded = list(csv.DictReader(stream))
    seen = 0
    scored = []
    maximum = 0.
    for rec in preds['records']:
        week=rec['week']
        p,_=build(week,**PARAM)
        archived=sel[sel.week==week].iloc[0]
        ref=compare_priority(p)
        joint=ref['joint']
        row=dict(week=week,baseline_status=rec['baseline_status'],oracle_status=joint['status'])
        scored.append(row)
        if joint['status']!='optimal':
            assert not rec['modes'] and pd.isna(archived.joint_energy)
            row['reason']=rec['reason']
            continue
        P,J,W=[ref[k]['objective_value'] for k in ('priority','joint','minimum')]
        assert max(abs(P-archived.priority_energy),abs(J-archived.joint_energy))<TOL
        row.update(priority_min=P,joint_min=J)
        if rec['baseline_status']!='optimal':
            row['reason']='no_feasible_start_but_joint_feasible'
            continue
        q0=rec['baseline_allocations']
        E,w0,err=check_fixed(p,q0,[])
        assert max(abs(E-rec['baseline_energy']),abs(w0-W),abs(w0-rec['baseline_call_work'])) < TOL
        row.update(baseline=E,baseline_call_work=w0,
                   archived_baseline_delta=E-archived.electrical_energy)
        names=pd.read_csv(data_paths(week)[0]).job_name.tolist()
        for mode,r in rec['modes'].items():
            rows=[x for x in expanded if int(x['week'])==week and x['mode']==mode]
            seen+=len(rows)
            assert all(x['job_name']==names[int(x['job_index'])] for x in rows)
            moves=[[int(x['job_index']),int(x['from_hour']),int(x['to_hour']),
                    float(x['work_gpu_hours'])] for x in rows]
            assert moves==r['moves']
            energy,work,error=check_fixed(p,q0,moves)
            moved=sum(x[3] for x in moves)
            assert moved <= BUDGET+TOL
            maximum=max(maximum,err,error,abs(energy-r['after']),abs(E-r['before']),
                        abs(work-w0-r['call_change']))
            assert maximum<=TOL
            if mode=='fixed_call_work':
                assert abs(work-w0)<=TOL and energy>=P-TOL
            assert energy>=J-TOL and ((r['status']=='move') == (E-energy>TOL))
            if r['status']!='move':
                assert not moves
            row[mode]=dict(status=r['status'],reason=r['reason'],energy=energy,saving=E-energy,
                           call_change=work-w0,moved_work=moved,jobs=len(set(x[0] for x in moves)),
                           transfers=len(moves),active_windows=r['active_count'],step=r['step'])
        print('scored',week,flush=True)
    assert seen==len(expanded)
    put_json(folder/'scores.json',dict(frozen_hashes=hashes,max_error=maximum,
                                      tolerance=TOL,records=scored))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('freeze','score'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    (freeze if args.stage=='freeze' else score)(args.out)
