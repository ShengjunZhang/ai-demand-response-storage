"""Retrospective interval attribution and the frozen one-factor sensitivity set."""
from pathlib import Path
import argparse,gzip,json,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_phase109 import build,pack
from transition_assets.phase109_sizing import size
from transition_assets.phase109_audit import task_error,battery_dual_error
from transition_assets.phase110_boundary import electrical_schedule,boundary,audit_boundary,physical_error,TOL
from transition_assets.phase111_intervals import capacity_profile,mandatory_work,interval_pressure


def records(path):
    with gzip.open(path,'rt') as z:return {r['case_id']:r for r in map(json.loads,z)}


def sensitivity_keys():
    d=json.loads((ROOT/'data/raw/phase111/design.json').read_text());s=d['sensitivity'];keys=[]
    for week in d['weeks']:
        for slack in s['delay_hours']:
            keys.append(dict(week=week,slack=slack,fixed_ratio=s['central_fixed_ratio'],axis='delay'))
        for ratio in s['fixed_electrical_ratios']:
            if ratio!=s['central_fixed_ratio']:
                keys.append(dict(week=week,slack=s['central_delay'],fixed_ratio=ratio,axis='fixed_power'))
    return keys


def build_sensitivity(key):
    s=json.loads((ROOT/'data/raw/phase111/design.json').read_text())['sensitivity']
    p,H=build(key['week'],key['slack'],s['response_fraction'],s['power_fraction'],s['gap_hours'])
    p.fixed=p.fixed*key['fixed_ratio']
    return p,H


def interval_row(key,name,r,source_energy):
    w=r['window'];f=np.asarray(r['increment']);i,j=w['start'],w['end']
    return dict(**key,profile=name,energy=source_energy,interval_energy=r['energy'],
        kind=w['kind'],start=i,end=j,factor=w['factor'],duration=j-i,
        prefix_bound=r['class_bounds']['prefix']['value'],
        internal_bound=r['class_bounds']['internal']['value'],
        suffix_bound=r['class_bounds']['suffix']['value'],cycle_margin=r['cycle_margin'],
        recharge_inside=float(sum(np.maximum(f[i:j],0.))),
        discharge_inside=float(sum(np.maximum(-f[i:j],0.))),physical_error=r['physical_error'])


def mechanism(p,base,joint,baseline_name):
    w=base['window'];i,j=w['start'],w['end'];beta=w['factor']
    fb=np.asarray(base['increment']);fj=np.asarray(joint['increment'])
    hourly=(fj-fb)/beta;mask=np.zeros(p.T,bool);mask[i:j]=True
    calls=np.isin(np.arange(p.T),p.events)
    relief=float(sum(hourly[mask]));call=float(sum(hourly[mask&calls]))
    penalty=joint['energy']-interval_pressure(fj,w)
    gap=base['energy']-joint['energy']
    assert abs(gap-relief+penalty)<TOL
    assert penalty>=-TOL
    work=float(sum(base['witness']['compute'][i:j])*p.dt)
    must=mandatory_work(p,i,j)
    return dict(baseline=baseline_name,energy_gap=gap,kind=w['kind'],start=i,end=j,duration=j-i,
        interval_relief=relief,call_relief=call,noncall_relief=relief-call,
        switching_penalty=penalty,task_work_inside=work,mandatory_work=must,
        mandatory_share=must/work if work>1e-9 else np.nan,
        fixed_energy_inside=float(sum(p.fixed[i:j])*p.dt),
        recharge_inside=float(sum(np.maximum(fb[i:j],0.))),
        discharge_inside=float(sum(np.maximum(-fb[i:j],0.))),
        call_hours_inside=int(sum(mask&calls)),joint_start=joint['window']['start'],
        joint_end=joint['window']['end'],joint_kind=joint['window']['kind'])


def run(out):
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    d=pd.read_csv(ROOT/'outputs/phase110/configurations.csv')
    old=records(ROOT/'outputs/phase109/witnesses.jsonl.gz')
    new=records(ROOT/'outputs/phase110/witnesses.jsonl.gz')
    profiles=[];attributions=[];sensitivity=[];count=0
    with gzip.GzipFile(out/'witnesses.jsonl.gz','wb',mtime=0) as dest:
        for row in d.to_dict('records'):
            k=int(row['case_id']);key={n:row[n] for n in ['case_id','week','slack','response_fraction','power_fraction','gap']}
            p,H=build(int(row['week']),int(row['slack']),row['response_fraction'],row['power_fraction'],int(row['gap']))
            witnesses={'rigid':old[k]['witnesses']['rigid'],'joint':old[k]['witnesses']['joint'],'electrical':new[k]['baseline']}
            intervals={}
            for name,witness in witnesses.items():
                if witness['status']!='optimal':continue
                r=capacity_profile(p,witness['compute'])
                if r['status']!='optimal' or abs(r['energy']-witness['energy'])>TOL:
                    raise RuntimeError(('profile disagreement',k,name,r.get('energy'),witness['energy']))
                intervals[name]=r;profiles.append(interval_row(key,name,r,witness['energy']))
            if intervals:
                name='electrical' if intervals['electrical']['energy']<intervals['rigid']['energy']-1e-9 else 'rigid'
                base=intervals[name]
                profiles.append(interval_row(key,'safeguarded',base,base['energy']))
                attributions.append(dict(**key,status='optimal',rigid_energy=intervals['rigid']['energy'],
                    joint_energy=intervals['joint']['energy'],**mechanism(p,base,intervals['joint'],name)))
            else:attributions.append(dict(**key,status=row['boundary_status']))
            dest.write((json.dumps(pack(dict(kind='primary',case_id=k,intervals=intervals)),separators=(',',':'))+'\n').encode())
            count+=1
            if count%54==0:print(f'Primary {count}/378; {time.monotonic()-start:.1f}s',flush=True)
        pd.DataFrame(profiles).to_csv(out/'profile_intervals.csv',index=False,float_format='%.12g')
        pd.DataFrame(attributions).to_csv(out/'mechanism.csv',index=False,float_format='%.12g')
        for k,key in enumerate(sensitivity_keys()):
            if time.monotonic()-start>1800:raise TimeoutError('Whole-run limit exceeded')
            p,H=build_sensitivity(key)
            witnesses=dict(rigid=size(p,compute=p.reference()),joint=size(p))
            q=electrical_schedule(p)
            if q['status']=='optimal':
                e=size(p,compute=q['compute']);e.update({n:q[n] for n in ['q','qj','qt']})
            else:e=dict(status='infeasible')
            witnesses['electrical']=e
            b=boundary(p);assert audit_boundary(p,b)<TOL
            intervals={};row=dict(case_id=k,**key,peak=H,boundary_status=b['status'])
            for name,w in witnesses.items():
                row[name+'_status']=w['status'];row[name+'_energy']=w.get('energy',np.nan)
                if w['status']!='optimal':continue
                assert physical_error(p,w)<TOL
                if name!='rigid':assert task_error(p,w)<TOL
                else:assert max(abs(w['compute']-p.reference()))<TOL
                if name!='joint':assert battery_dual_error(p,w)<TOL
                r=capacity_profile(p,w['compute'])
                assert r['status']=='optimal' and abs(r['energy']-w['energy'])<TOL
                intervals[name]=r
            if 'joint' in intervals:
                eligible=[n for n in ['rigid','electrical'] if n in intervals]
                if eligible:
                    name=min(eligible,key=lambda n:intervals[n]['energy'])
                    row.update(mechanism(p,intervals[name],intervals['joint'],name))
            sensitivity.append(row)
            dest.write((json.dumps(pack(dict(kind='sensitivity',case_id=k,key=key,
                witnesses=witnesses,intervals=intervals,boundary=b)),separators=(',',':'))+'\n').encode())
            pd.DataFrame(sensitivity).to_csv(out/'sensitivity.csv',index=False,float_format='%.12g')
            print(f'Sensitivity {k+1}/42; {time.monotonic()-start:.1f}s',flush=True)
    (out/'run.json').write_text(json.dumps(dict(primary_cells=count,profile_rows=len(profiles),
        sensitivity_cells=len(sensitivity),elapsed_seconds=time.monotonic()-start),indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='outputs/phase111')
    run(ROOT/ap.parse_args().output)
