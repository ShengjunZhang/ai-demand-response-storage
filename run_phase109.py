"""Fixed equal-service configurations; all rows and physical witnesses retained."""
from pathlib import Path
import argparse,gzip,json,sys,time,itertools
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from transition_assets.phase109_sizing import Problem,compare

def pack(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {k:pack(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [pack(v) for v in obj]
    return obj

def build(week,slack,response,power,gap,fixed_on=True,idle_ratio=0.):
    f=pd.read_csv(ROOT/f'data/processed/phase109/week_{week}_jobs.csv')
    fixed=pd.read_csv(ROOT/f'data/processed/phase109/week_{week}_fixed.csv').gpu_allocation.to_numpy()
    jobs=[(int(np.ceil(r.launch_hour)),int(np.ceil(r.launch_hour)+np.ceil(r.duration)+slack),
           r.duration*r.rate,r.rate) for r in f.itertuples()]
    template=Problem(jobs,fixed,np.zeros(192),np.zeros(192),0,[72,73,74+gap,75+gap],0)
    dynamic=template.reference()+fixed;peak=float(max(dynamic));capacity=1.25*peak
    actual_fixed=fixed if fixed_on else np.zeros(192)
    idle=idle_ratio*capacity
    return Problem(jobs,actual_fixed+idle,capacity-actual_fixed,np.full(192,peak+idle),
                   power*peak,[72,73,74+gap,75+gap],response*peak),peak

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    d=json.loads((ROOT/'data/raw/phase109/design.json').read_text())
    cohort=json.loads((ROOT/'data/processed/phase109/cohort.json').read_text())
    weeks=[x['week'] for x in cohort['weeks'] if x['eligible'] and x['week']>=2]
    cases=[]
    for week,slack,r,p,gap in itertools.product(weeks,d['deadline_slack_hours'],
            d['response_fraction_of_total_reference_dynamic_peak'],d['inverter_fraction_of_total_reference_dynamic_peak'],d['gap_hours']):
        cases.append(dict(kind='primary',week=week,slack=slack,response_fraction=r,power_fraction=p,gap=gap,fixed_on=True,idle_ratio=0.))
    for week,on,idle in itertools.product(weeks,[False,True],[0.,.1,1/3]):
        cases.append(dict(kind='diagnostic',week=week,slack=6,response_fraction=.1,power_fraction=.25,gap=6,fixed_on=on,idle_ratio=idle))
    rows=[];start=time.monotonic()
    with gzip.GzipFile(out/'witnesses.jsonl.gz','wb',mtime=0) as z:
        for k,key in enumerate(cases):
            if time.monotonic()-start>1800:raise TimeoutError('Registered whole-run budget exceeded; partial rows retained')
            problem,peak=build(key['week'],key['slack'],key['response_fraction'],key['power_fraction'],key['gap'],key['fixed_on'],key['idle_ratio'])
            r=compare(problem);w=r.pop('witnesses')
            row=dict(case_id=k,**key,split='validation' if key['week']>=5 else 'development',peak_gpu=peak,**r)
            rows.append(row)
            z.write((json.dumps(pack(dict(case_id=k,key=key,witnesses=w)),separators=(',',':'))+'\n').encode())
            if (k+1)%18==0 or k+1==len(cases):
                pd.DataFrame(rows).to_csv(out/'configurations.csv',index=False,float_format='%.12g')
                print(f'{k+1}/{len(cases)} cells; {time.monotonic()-start:.1f}s',flush=True)
    report=dict(cells=len(rows),primary=sum(x['kind']=='primary' for x in rows),elapsed_seconds=time.monotonic()-start)
    (out/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs/phase109')
    run(ROOT/p.parse_args().output)
