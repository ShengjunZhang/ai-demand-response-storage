"""Independent interval enumeration, physical/task checks and preservation audit."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_phase109 import build
from scripts.run_phase111 import records,sensitivity_keys,build_sensitivity
from transition_assets.phase109_audit import task_error,battery_dual_error
from transition_assets.phase110_boundary import import_caps,physical_error,audit_boundary,TOL


def audit_interval(p,r,source):
    u=np.asarray(source['compute']);h=import_caps(p);d=h-p.fixed-u
    f=np.where(d<0,d/p.eta,p.eta*np.minimum(p.power,d))*p.dt
    F=np.r_[0.,np.cumsum(f)];T=p.T
    all_pairs=F[:,None]-F[None,:]
    internal=max(0.,float(np.max(all_pairs[np.triu_indices(T+1,1)])))
    prefix=max(0.,float(np.max(-F[1:]/p.soc_fraction)))
    suffix=max(0.,float(np.max((F[:-1]-F[-1])/(1-p.soc_fraction))))
    E=max(internal,prefix,suffix)
    errors=[physical_error(p,r['witness']),abs(E-source['energy']),abs(E-r['energy']),
            float(np.max(abs(u-np.asarray(r['witness']['compute'])))),
            float(np.max(abs(f-np.asarray(r['increment'])))),abs(sum(f)-r['cycle_margin'])]
    for name,value in [('internal',internal),('prefix',prefix),('suffix',suffix)]:
        w=r['class_bounds'][name];i,j=w['start'],w['end']
        assert 0<=i<=j<=T
        factor={'internal':1.,'prefix':p.soc_fraction,'suffix':1-p.soc_fraction}[name]
        errors.extend([abs(w['factor']-factor),abs(value-w['value'])])
        if value>0:errors.append(abs(value+sum(f[i:j])/factor))
        if name=='prefix':assert i==0
        if name=='suffix' and value>0:assert j==T
    w=r['window'];assert w==r['class_bounds'][w['kind']]
    errors.append(abs(w['value']-E))
    assert np.isfinite(errors).all()
    return max(errors)


def audit_mechanism(p,m,intervals):
    if pd.isna(m.energy_gap):return 0.
    b=intervals[m.baseline];j=intervals['joint'];w=b['window']
    i,e=w['start'],w['end'];factor=w['factor']
    fb=np.asarray(b['increment']);fj=np.asarray(j['increment'])
    relief=sum((fj-fb)[i:e])/factor
    call=sum((fj[t]-fb[t])/factor for t in p.events if i<=t<e)
    penalty=j['energy']+sum(fj[i:e])/factor
    err=max(abs(m.energy_gap-b['energy']+j['energy']),abs(m.interval_relief-relief),
            abs(m.call_relief-call),abs(m.noncall_relief-(relief-call)),
            abs(m.switching_penalty-penalty),abs(m.energy_gap-relief+penalty))
    mandatory=0.
    for a,d,work,rate in p.jobs:
        outside=sum(not i<=t<e for t in range(a,min(d,p.T)))
        mandatory+=max(0,work-rate*p.dt*outside)
    actual=sum(b['witness']['compute'][i:e])*p.dt
    return max(err,abs(m.mandatory_work-mandatory),mandatory-actual,abs(actual-m.task_work_inside))


def check(out,standalone=False):
    primary=pd.read_csv(ROOT/'outputs/phase110/configurations.csv').set_index('case_id')
    m=pd.read_csv(out/'mechanism.csv').set_index('case_id')
    s=pd.read_csv(out/'sensitivity.csv').set_index('case_id')
    pr=pd.read_csv(out/'profile_intervals.csv')
    assert len(m)==378 and m.index.is_unique and len(s)==42 and s.index.is_unique
    assert len(pr)==1176 and not pr[['case_id','profile']].duplicated().any()
    old=records(ROOT/'outputs/phase109/witnesses.jsonl.gz');new=records(ROOT/'outputs/phase110/witnesses.jsonl.gz')
    seen={'primary':[],'sensitivity':[]};error=0.;physical=0;fixed_duals=0;keys=sensitivity_keys()
    with gzip.open(out/'witnesses.jsonl.gz','rt') as z:
        for x in map(json.loads,z):
            kind=x['kind'];k=x['case_id'];seen[kind].append(k)
            if kind=='primary':
                row=primary.loc[k];p,H=build(int(row.week),int(row.slack),row.response_fraction,row.power_fraction,int(row.gap))
                sources=dict(rigid=old[k]['witnesses']['rigid'],joint=old[k]['witnesses']['joint'],electrical=new[k]['baseline'])
                mm=m.loc[k]
                assert (mm.status=='optimal')==(row.joint_status=='optimal')
            else:
                assert x['key']==keys[k]
                row=s.loc[k];p,H=build_sensitivity(keys[k]);sources=x['witnesses'];mm=row
                error=max(error,audit_boundary(p,x['boundary']))
                assert row.boundary_status==x['boundary']['status']
                assert (row.boundary_status=='finite_energy')==(sources['joint']['status']=='optimal')
                original,_=build(keys[k]['week'],keys[k]['slack'],.1,.25,6)
                assert np.array_equal(p.capacity,original.capacity) and np.array_equal(p.feeder,original.feeder)
                assert p.power==original.power and p.response==original.response
            for name,w in sources.items():
                if w['status']!='optimal':
                    assert name not in x['intervals'];continue
                r=x['intervals'][name];error=max(error,audit_interval(p,r,w));physical+=1
                if kind=='sensitivity':
                    error=max(error,physical_error(p,w));physical+=1
                    if name=='rigid':error=max(error,float(np.max(abs(np.asarray(w['compute'])-p.reference()))))
                    else:error=max(error,task_error(p,w))
                    if name!='joint':error=max(error,battery_dual_error(p,w));fixed_duals+=1
                    assert row[name+'_status']==w['status'] and abs(row[name+'_energy']-w['energy'])<TOL
                else:
                    prr=pr[(pr.case_id==k)&(pr.profile==name)].iloc[0]
                    error=max(error,abs(prr.energy-w['energy']),abs(prr.interval_energy-r['energy']))
                    assert prr.start==r['window']['start'] and prr.end==r['window']['end'] and prr.kind==r['window']['kind']
            if x['intervals'] and 'energy_gap' in mm and pd.notna(mm.energy_gap):
                error=max(error,audit_mechanism(p,mm,x['intervals']))
            assert error<TOL,(kind,k,error)
    assert sorted(seen['primary'])==sorted(primary.index) and sorted(seen['sensitivity'])==list(range(42))
    hashes=0
    if not standalone:
        for rel,digest in json.loads((ROOT/'data/raw/phase111/freeze.json').read_text()).items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
            hashes+=1
    result=dict(primary_cells=378,profile_rows=len(pr),sensitivity_cells=42,
        interval_profiles=882+sum(s[c+'_status'].eq('optimal').sum() for c in ['rigid','joint','electrical']),
        physical_checks=physical,new_fixed_profile_duals=fixed_duals,maximum_residual=error,protected_files=hashes)
    result={k:int(v) if isinstance(v,np.integer) else v for k,v in result.items()}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='outputs/phase111');ap.add_argument('--standalone',action='store_true')
    a=ap.parse_args();check(ROOT/a.output,a.standalone)
