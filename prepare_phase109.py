"""Rebuild the weekly cohorts from the original, checksum-verified task archive."""
from pathlib import Path
import hashlib, json, tarfile, math, argparse
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/phase109'; OUT=ROOT/'data/processed/phase109'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    design=json.loads((RAW/'design.json').read_text())
    source=ROOT/design['source_archive'];assert digest(source)==design['source_sha256']
    cols='job_name task_name inst_num status start_time end_time plan_cpu plan_mem plan_gpu gpu_type'.split()
    with tarfile.open(source) as tar:
        member=next(m for m in tar.getmembers() if m.name.endswith('.csv'))
        f=pd.read_csv(tar.extractfile(member),names=cols)
    duration=(f.end_time-f.start_time)/3600
    supported=(f.inst_num==1)&(f.status=='Terminated')&(f.gpu_type=='V100')&(f.plan_gpu>0)&(duration>0)&(f.start_time>0)
    flex=supported&~f.job_name.duplicated(keep=False)&(duration<=6)
    f['duration']=duration;f['rate']=f.plan_gpu/100
    OUT.mkdir(parents=True,exist_ok=True)
    coverage=[]
    for week in design['retained_weeks']:
        start=design['origin_seconds']+(week-1)*168*3600
        chosen=flex&(f.start_time>=start)&(f.start_time<start+168*3600)
        jobs=f.loc[chosen,['job_name','start_time','duration','rate']].copy()
        jobs['launch_hour']=(jobs.start_time-start)/3600
        jobs=jobs.sort_values(['launch_hour','job_name'],kind='stable')
        path=OUT/f'week_{week}_jobs.csv'
        jobs[['job_name','launch_hour','duration','rate']].to_csv(path,index=False,float_format='%.12g')
        background=np.zeros(192)
        fixed=f.loc[supported&~chosen&(f.start_time<start+192*3600)&(f.end_time>start)]
        for row in fixed.itertuples():
            release=math.ceil((row.start_time-start)/3600)
            for t in range(max(0,release),min(192,math.ceil(release+row.duration))):
                background[t]+=row.rate*min(1.,max(0.,row.duration-(t-release)))
        bgpath=OUT/f'week_{week}_fixed.csv'
        pd.DataFrame({'hour':np.arange(192),'gpu_allocation':background}).to_csv(bgpath,index=False,float_format='%.12g')
        eligible=len(jobs)>=30 and f.end_time.max()>=start+192*3600
        coverage.append(dict(week=week,flexible_tasks=len(jobs),fixed_records=len(fixed),
            flexible_gpu_hours=float((jobs.duration*jobs.rate).sum()),fixed_gpu_hours=float(background.sum()),
            eligible=bool(eligible),split='validation' if week>=5 else 'development',
            jobs_sha256=digest(path),fixed_sha256=digest(bgpath)))
    report=dict(source_rows=len(f),supported_single_instance_records=int(supported.sum()),
                flexible_eligible_source_records=int(flex.sum()),weeks=coverage,
                design_sha256=digest(RAW/'design.json'),fixed_power_is_measured=False)
    (OUT/'cohort.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
