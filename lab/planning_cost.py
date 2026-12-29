"""Summarize the exact validation budget, separately from the race scores.

All elapsed times below come from the final line of one finished file.
The totals are sums of elapsed seconds, not exclusive wall-clock duration.
"""
from pathlib import Path
import csv,json
import numpy as np
from choose import FINALISTS,ACTORS
from screen_report import collect,summarize

def summarize_budget():
    grid={k:{'starts':0,'batches':0,'elapsed':0.} for k in ACTORS}
    other={k:{'starts':0,'batches':0,'elapsed':0.} for k in ACTORS}
    entries=collect()
    for f in sorted(Path('sensitivity').glob('*.csv')):
        with f.open() as h: rows=list(csv.DictReader(h))
        panel=f.stem.split('-')[0]
        actor=rows[0]['controller'];name=rows[0]['candidate']
        assert all(q['controller']==actor and q['candidate']==name for q in rows)
        assert all(int(q['n'])==128 for q in rows)
        correct=panel in ('select','expand') and name in FINALISTS
        wall=[float(q['wall']) for q in rows]
        assert len(rows) and min(wall)>0 and np.all(np.diff(wall)>0)
        bucket=(grid if correct else other)[actor]
        bucket['elapsed']+=wall[-1]
        bucket['starts']+=128*len(rows)
        bucket['batches']+=len(rows)
    # Durations do not enter the choice. They quantify the fit-time budget.
    assert all(d['starts']==128*60*len(FINALISTS) for d in grid.values())
    assert all(len(entries[(panel,a,name)])==n for panel,n in [('select',40),('expand',20)]
               for a in ACTORS for name in FINALISTS)
    for bucket in (grid,other):
        for d in bucket.values():d['elapsed']=round(d['elapsed'],4)
    return dict(settings=len(FINALISTS),grid=grid,development=other)

def operating_points():
    x=json.loads(Path('chosen.json').read_text())
    data=collect()
    out={}
    for actor in ACTORS:
        name=x['name'] if actor=='refined' else x['independent'][actor]['name']
        out[actor]={}
        for setting in dict.fromkeys((name,x['name'])):
            vals={**data[('select',actor,setting)],**data[('expand',actor,setting)]}
            rows=[r for (_,_,v,g),r in vals.items() if v==2. and g==16]
            n,lost,fail,time,margin=summarize(rows)
            assert n==3200
            out[actor][setting]=dict(n=n,passed=8*n-lost,finished=n-fail,seconds=time)
    return out

def latency(file):
    arr=np.loadtxt(file,delimiter=',',skiprows=1)
    assert set(arr[:,0])==set(range(5)) and arr[:,4].max()<1.e-3
    assert arr.shape[1]==5 and np.all(arr[:,2:4]>=0.)
    stages=np.percentile(arr[:,2:4],[50,95,99],axis=0)
    return dict(n=len(arr),percentiles=[50,95,99],observe_ms=stages[:,0].tolist(),
                 decision_ms=stages[:,1].tolist(),max_abs_gap=float(arr[:,4].max()))

def make():
    out=dict(validation=summarize_budget(),chosen=operating_points(),timing=latency('latency.csv'),laptop=latency('latency-local.csv'),
             student=latency('latency-student.csv'),studentLaptop=latency('latency-student-local.csv'))
    return out
if __name__=='__main__':print(json.dumps(make(),indent=1))
