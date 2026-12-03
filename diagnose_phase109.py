from pathlib import Path
import json,gzip,sys,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from scripts.run_phase109 import build,pack
from transition_assets.phase109_profiles import profile_size
from transition_assets.phase109_sizing import size

def run(out):
    weeks=[w['week'] for w in json.loads((ROOT/'data/processed/phase109/cohort.json').read_text())['weeks'] if w['eligible'] and w['week']>=2]
    rows=[];records=[]
    for week in weeks:
        p,peak=build(week,6,.1,.25,6)
        r=profile_size(p);fluid=size(p)
        row=dict(week=week,status=r['status'],energy=r.get('energy'),lower_bound=r.get('lower_bound'),gap=r.get('gap'),fluid_energy=fluid.get('energy'))
        rows.append(row);records.append(dict(week=week,result=r));print(row,flush=True)
    pd.DataFrame(rows).to_csv(out/'fixed_profiles.csv',index=False,float_format='%.12g')
    with gzip.GzipFile(out/'fixed_profiles.json.gz','wb',mtime=0) as z:z.write(json.dumps(pack(records),separators=(',',':')).encode())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs/phase109')
    run(ROOT/p.parse_args().output)
