"""Freeze from two early windows, replay four later ones, then score offline."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transition_assets.phase109_sizing import Problem, size
from transition_assets.phase117_rolling import Config, Job, MODES, TOL, replay, score


def paths(week):
    base = ROOT/'data'/'processed'/'phase109'
    return [base/f'week_{week}_{suffix}.csv' for suffix in ('jobs','fixed')]


def hash_files(files):
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def load(week):
    p,q = paths(week)
    with p.open(encoding='utf-8') as f:
        jobs=[]
        for r in csv.DictReader(f):
            a=math.ceil(float(r['launch_hour']))
            tau,v=float(r['duration']),float(r['rate'])
            jobs.append(Job(r['job_name'],a,a+math.ceil(tau)+2,tau*v,v))
    with q.open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    assert [int(r['hour']) for r in rows]==list(range(192))
    return jobs,np.array([float(r['gpu_allocation']) for r in rows])


def make_problem(jobs,fixed,c):
    return Problem([(j.a,j.d,j.w,j.v) for j in jobs],fixed,c.compute-fixed,
                   np.full(len(fixed),c.feeder),c.power,list(c.calls),c.response,eta=c.eta)


def dump(path,obj):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def table(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def calibrate(folder):
    peaks=[]
    for week in (2,3):
        jobs,fixed=load(week)
        ref=fixed.copy()
        for j in jobs:
            for t in range(j.a,j.d):
                ref[t]+=min(j.v,max(0.,j.w-(t-j.a)*j.v))
        peaks.append(float(max(ref)))
    h=max(peaks)
    c=Config(192,h,1.25*h,.25*h,2*.1*h/.95,.1*h,(72,73,76,77))
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/'contract.json',dict(config=asdict(c),calibration_weeks=[2,3],
         calibration_peaks=peaks,buffer_week=4,evaluation_weeks=[5,6,7,8],
         hashes=hash_files(paths(2)+paths(3))))


def evaluate(folder):
    spec=json.loads((folder/'contract.json').read_text())
    assert spec['hashes']==hash_files(paths(2)+paths(3))
    c=Config(**spec['config'])
    testweeks=spec['evaluation_weeks']
    weeks={w:load(w) for w in testweeks}
    traces=[]; work=[]; scores=[]
    for week,(jobs,bg) in weeks.items():
        arrivals=defaultdict(list)
        for j in jobs: arrivals[j.a].append(j)
        for mode in MODES:
            tr,q=replay(c,((float(f),arrivals[t]) for t,f in enumerate(bg)),mode)
            res=score(c,jobs,bg,tr,q)
            traces.extend(dict(week=week,rule=mode,**r) for r in tr)
            work.extend(dict(week=week,rule=mode,**r) for r in q)
            scores.append(dict(week=week,rule=mode,**res))
    table(folder/'hours.csv',traces)
    table(folder/'allocations.csv',work)
    table(folder/'rolling_scores.csv',scores)
    dump(folder/'inputs.json',hash_files([p for w in testweeks for p in paths(w)]))
    oracle=[]
    for week,(jobs,fixed) in weeks.items():
        p=make_problem(jobs,fixed,c)
        rigid=p.reference(); caps=p.feeder.copy()
        caps[p.events]=np.minimum(caps[p.events],(fixed+rigid)[p.events]-c.response)
        row=dict(week=week,negative_cap_hours=int(np.sum(caps < -TOL)),
                 fixed_only_power_violations=int(np.sum(fixed>caps+c.power+TOL)),
                 fixed_only_compute_violations=int(np.sum(fixed>c.compute+TOL)))
        for label,profile in [('rigid',rigid),('joint',None)]:
            result=size(p,profile)
            e=result.get('energy')
            if e is not None and (result['residual']>TOL or result['dual_residual']>TOL):
                raise RuntimeError('Unverified oracle')
            row[label+'_status']=result['status']
            row[label+'_minimum']=e
            row[label+'_fits']=bool(e is not None and e<=c.energy+TOL)
        if any(s['pass_all'] for s in scores if s['week']==week):
            assert row['joint_fits']
        oracle.append(row)
    table(folder/'offline.csv',oracle)
    for r in scores: print(r)
    for r in oracle: print(r)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('calibrate','evaluate'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    (calibrate if args.stage=='calibrate' else evaluate)(args.out)
