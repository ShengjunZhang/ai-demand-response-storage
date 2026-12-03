"""Audit saved boundary decisions and independently reconstructed certificates."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_phase109 import build
from transition_assets.phase109_audit import battery_dual_error,task_error
from transition_assets.phase109_sizing import verify
from transition_assets.phase110_boundary import audit_boundary,import_caps,physical_error,TOL

def check(out,standalone=False):
    f=pd.read_csv(out/'configurations.csv').set_index('case_id');seen=[];maximum=0.;physical=0;duals=0
    if len(f)!=378 or not f.index.is_unique:raise ValueError('Incomplete primary grid')
    with gzip.open(out/'witnesses.jsonl.gz','rt') as z:
        for line in z:
            x=json.loads(line);k=x['case_id'];seen.append(k);r=f.loc[k]
            p,peak=build(int(r.week),int(r.slack),r.response_fraction,r.power_fraction,int(r.gap))
            b=x['boundary'];e=audit_boundary(p,b);maximum=max(maximum,e)
            assert b['status']==r.boundary_status
            assert (b['status']=='finite_energy')==(r.joint_status=='optimal')
            if b['status']!='negative_import_cap':duals+=1
            if 'cycle_certificate' in b:duals+=1
            if b['status']=='finite_energy':
                physical+=1
                assert abs(b['witness']['energy']-r.constructed_energy)<TOL
            q=x['schedule'];s=x['baseline'];assert s['status']==r.electrical_status
            if q['status']=='optimal':
                maximum=max(maximum,task_error(p,q))
                assert max(p.fixed+np.asarray(q['compute'])-import_caps(p)-p.power)<TOL
            if s['status']=='optimal':
                physical+=1;duals+=1
                maximum=max(maximum,physical_error(p,s),task_error(p,s),battery_dual_error(p,s))
                assert abs(s['energy']-r.electrical_energy)<TOL
                assert max(abs(np.asarray(q['compute'])-np.asarray(s['compute'])))<TOL
            assert maximum<TOL,(k,maximum)
    assert sorted(seen)==sorted(f.index)
    hashes=0
    if not standalone:
        for rel,expected in json.loads((ROOT/'data/raw/phase110/freeze.json').read_text()).items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
            hashes+=1
    result=dict(cells=len(f),physical_witnesses=physical,independent_dual_certificates=duals,
                maximum_residual=maximum,protected_hashes=hashes)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='outputs/phase110');ap.add_argument('--standalone',action='store_true')
    a=ap.parse_args();check(ROOT/a.output,a.standalone)
