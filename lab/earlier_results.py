"""Recompute the first comparison after the panel was retired.

Do not change the courses used by the confirmation evaluator, even temporarily.
"""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
import report
from course import SEEDS,starts,PILOT_BASES,CONDITIONS,HEADER

ROOT=Path('earlier')
MODELS=('mpc','reliable','ppo','motion','flight','dreamer','tunedppo','tunedmotion','refined')

def check_original():
    lock=json.loads((ROOT/'frozen.json').read_text())
    for name,digest in lock['sha256'].items():
        p=ROOT/name
        if not p.is_file():p=Path(name)
        assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,(name,p)
    print('First comparison',lock['utc'],len(lock['sha256']),'locked files checked')

def earlier(key):
    groups={k:[] for k in CONDITIONS}
    layouts=[(base+i*7211,int(t)) for base in PILOT_BASES for i,t in enumerate(starts(base))]
    for seed in SEEDS:
        p=ROOT/'scores'/f'{key}-{seed}.csv'
        rows=report.read(p)
        assert len(rows)==len(CONDITIONS)*512
        for j,condition in enumerate(CONDITIONS):
            part=rows[512*j:512*(j+1)]
            assert list(part[0])==HEADER
            assert [(int(x['course']),int(x['start'])) for x in part]==layouts
            assert all(r['mode']==key and int(r['seed'])==seed and (float(r['speed']),int(r['gap']))==condition for r in part)
            # Trials expects the current panel's IDs and verifies row order.
            # Preserve the original data and implement the four array fields
            # used for historical aggregation without rewriting any IDs.
            groups[condition].extend(part)
    class Historical(report.Trials):
        def __init__(self,rows):
            def col(name,dtype=float):
                return np.array([dtype(x[name]) for x in rows]).reshape(5,512)
            self.code=col('result',int)
            self.time=col('time')
            self.speed=col('x')/self.time
            self.ok=self.code==1
            self.gates=col('gates',int)
            assert np.all(self.ok==(self.gates==8))
            self.rows=rows
    return {k:Historical(v) for k,v in groups.items()}

def summarize():
    check_original()
    data={name:earlier(name) for name in MODELS}
    tool=report.Paired()
    out=[]
    for v,gap in CONDITIONS:
        full=data['refined'][v,gap]
        scores={name:d[v,gap].stats() for name,d in data.items()}
        paired={name:tool.compare(full,d[v,gap]) for name,d in data.items() if name!='refined'}
        offset=[float(d['time'])-(int(d['start'])+gap)*.1 for d in full.rows if d['result']=='3']
        out.append(dict(speed=v,gap=gap/10,scores=scores,paired=paired,miss_dt=offset))
        if v==2. and gap in (16,20):
            for key in MODELS:
                r=scores[key]
                print(gap,key,round(r['gates']*r['n']),r['finished'],round(r['seconds'],4))
    assert out[-1]['scores']['refined']['finished']==2558 and out[-1]['scores']['tunedppo']['finished']==2559
    report.write(ROOT/'results.json',out)
if __name__=='__main__':summarize()
