"""Run the frozen electrical-boundary comparison, preserving every primary cell."""
from pathlib import Path
import argparse,gzip,json,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_phase109 import build,pack
from transition_assets.phase109_sizing import size
from transition_assets.phase109_audit import battery_dual_error,task_error
from transition_assets.phase110_boundary import boundary,electrical_schedule,audit_boundary,fixed_boundary,TOL

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    source=pd.read_csv(ROOT/'outputs/phase109/configurations.csv')
    source=source[source.kind=='primary'];rows=[];start=time.monotonic()
    with gzip.GzipFile(out/'witnesses.jsonl.gz','wb',mtime=0) as dest:
        for old in source.to_dict('records'):
            if time.monotonic()-start>1800:raise TimeoutError('Frozen whole-run limit exceeded')
            p,peak=build(old['week'],old['slack'],old['response_fraction'],old['power_fraction'],old['gap'])
            t=time.perf_counter();b=boundary(p);bt=time.perf_counter()-t
            error=audit_boundary(p,b)
            if error>TOL:raise RuntimeError(('boundary certificate',old['case_id'],error))
            agree=(b['status']=='finite_energy')==(old['joint_status']=='optimal')
            if not agree:raise RuntimeError(('oracle disagreement',old['case_id'],b['status']))
            t=time.perf_counter();q=electrical_schedule(p)
            if q['status']=='optimal':
                f=fixed_boundary(p,q['compute']);s=size(p,compute=q['compute'])
                s.update({k:q[k] for k in ['q','qj','qt']})
                qe=task_error(p,q)
                if qe>TOL:raise RuntimeError(('task witness',qe))
                se=battery_dual_error(p,s) if s['status']=='optimal' else 0.
                if se>TOL:raise RuntimeError(('baseline dual',se))
                if (s['status']=='optimal')!=(f['status']=='finite_energy'):
                    raise RuntimeError(('fixed-profile disagreement',old['case_id']))
            else:s=dict(status='infeasible');f=dict(status='power_shortfall');qe=se=0.
            st=time.perf_counter()-t
            E=s.get('energy',np.nan)
            fallback=min(old['rigid_energy'],E) if np.isfinite(old['rigid_energy']) and np.isfinite(E) else old['rigid_energy']
            rows.append(dict(**old,boundary_status=b['status'],overload=b.get('overload',np.nan),
                cycle_margin=b.get('cycle_margin',np.nan),constructed_energy=b.get('constructed_energy',np.nan),
                electrical_status=s['status'],electrical_energy=E,electrical_fallback=fallback,
                electrical_profile_boundary=f['status'],boundary_error=error,task_error=qe,baseline_dual_error=se,
                oracle_agrees=agree,boundary_seconds=bt,baseline_seconds=st))
            dest.write((json.dumps(pack(dict(case_id=old['case_id'],boundary=b,schedule=q,baseline=s)),
                separators=(',',':'))+'\n').encode())
            if len(rows)%18==0 or len(rows)==len(source):
                pd.DataFrame(rows).to_csv(out/'configurations.csv',index=False,float_format='%.12g')
                print(f'{len(rows)}/{len(source)}; {time.monotonic()-start:.1f}s',flush=True)
    frame=pd.DataFrame(rows);valid=frame[frame.joint_status=='optimal']
    gaps=valid.electrical_energy-valid.joint_energy
    fallback_gaps=valid.electrical_fallback-valid.joint_energy
    summary=dict(cells=len(frame),boundary_counts=frame.boundary_status.value_counts().to_dict(),
        all_agree=bool(frame.oracle_agrees.all()),electrical_feasible=int((valid.electrical_status=='optimal').sum()),
        electrical_joint_ties=int((abs(gaps)<=TOL).sum()),electrical_larger=int((gaps>TOL).sum()),
        electrical_infeasible=int((valid.electrical_status!='optimal').sum()),
        fallback_joint_ties=int((abs(fallback_gaps)<=TOL).sum()),
        fallback_gap_median_percent_of_rigid=float(np.median(fallback_gaps/valid.rigid_energy*100)),
        fallback_gap_max_percent_of_rigid=float(np.max(fallback_gaps/valid.rigid_energy*100)),
        original_simple_failures=int((valid.simple_status!='optimal').sum()),
        repaired_original_simple_failures=int(((valid.simple_status!='optimal')&(valid.electrical_status=='optimal')).sum()),
        max_boundary_error=float(frame.boundary_error.max()),max_baseline_dual_error=float(frame.baseline_dual_error.max()),
        boundary_median_seconds=float(frame.boundary_seconds.median()),baseline_median_seconds=float(frame.baseline_seconds.median()),
        elapsed_seconds=time.monotonic()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='outputs/phase110')
    run(ROOT/ap.parse_args().output)
