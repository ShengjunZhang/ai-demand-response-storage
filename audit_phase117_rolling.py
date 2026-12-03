"""Recheck the distributed ledgers and replace every observation after hour 73."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from run_phase117_rolling import Config, MODES, TOL, hash_files, load, paths, replay, score


def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main(folder):
    contract=json.loads((folder/'contract.json').read_text())
    c=Config(**contract['config'])
    weeks=contract['evaluation_weeks']
    assert json.loads((folder/'inputs.json').read_text())==hash_files([p for w in weeks for p in paths(w)])
    tr=rows(folder/'hours.csv'); q=rows(folder/'allocations.csv')
    scores=rows(folder/'rolling_scores.csv'); checks=0
    for w in weeks:
        jobs,fixed=load(w)
        arrivals=defaultdict(list)
        for j in jobs:
            arrivals[j.a].append(j)
        for mode in MODES:
            def selected(records):
                return [r for r in records if int(r['week'])==w and r['rule']==mode]
            hour=[{k:int(v) if k=='hour' else float(v) for k,v in r.items() if k not in ('week','rule')}
                  for r in selected(tr)]
            work=[dict(hour=int(r['hour']),job=r['job'],work=float(r['work'])) for r in selected(q)]
            outcome=score(c,jobs,fixed,hour,work)
            expected,=selected(scores)
            for k,v in outcome.items():
                if isinstance(v,bool):
                    assert str(v)==expected[k]
                else:
                    assert abs(v-float(expected[k]))<TOL
            # Keep the first call, remove all subsequent arrivals and change every later fixed load.
            alternate=((float(f),arrivals[t]) if t<=73 else (0.,[]) for t,f in enumerate(fixed))
            alt,alloc=replay(c,alternate,mode)
            assert hour[:74]==alt[:74]
            assert [r for r in work if r['hour']<=73]==[r for r in alloc if r['hour']<=73]
            checks+=1
    print(f'{checks} saved trajectories rescored; all {checks} prefix-invariance checks passed.')


if __name__=='__main__':
    main(Path(sys.argv[1]))
