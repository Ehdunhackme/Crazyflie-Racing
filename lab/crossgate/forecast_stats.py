"""Paired pre-blackout errors. Every policy in a cell gets the same input."""
import csv,json
from collections import Counter
import numpy as np
from .forecast import COLS,RAW,TICKS,METHODS
from .layouts import SEEDS,DIAGNOSTIC,layouts
from .seal import DIR,verify
from bounded.metrics import Crossed,interval

ORDER=layouts(DIAGNOSTIC)
def load():
    rows=[]
    seconds=[]
    offsets=[]
    for seed in SEEDS:
        with (DIR/'forecast'/f'{seed}.csv').open() as f:
            log=csv.DictReader(f)
            assert log.fieldnames==[*COLS,*RAW,'verification','elapsed']
            data=list(log)
            assert len(data)==4*len(ORDER)
            for r,(speed,(k,j),s) in zip(data,((v,p,t) for v in (2.,0.) for p in ORDER for t in (1,2)),strict=True):
                assert int(r['seed'])==seed and int(r['course'])==k and float(r['speed'])==speed
                assert int(r['cut'])==j-1 and int(r['slot'])==s and float(r['verification'])<.002
                assert r['status'] in ('ended','seen','unseen','none')
                if r['status']=='seen':
                    assert 1<=int(r['gate'])<=8 and int(r['sightings'])>0 and 0<=int(r['age'])<=j-1
                    assert all(0.<=float(r[key])<1000 for key in RAW)
                else:assert all(r[key]=='' for key in RAW)
        rows.extend(data)
        seconds.append(float(data[-1]['elapsed']))
        offsets.append(max(float(r['verification']) for r in data))
    return rows,seconds,offsets

def summarise():
    verify('diagnostic')
    records,wall,verify_errors=load()
    draws=Crossed(n=len(ORDER))
    panels=[]
    for speed in (2.,0.):
        for slot in (1,2):
            x=[r for r in records if float(r['speed'])==speed and int(r['slot'])==slot]
            statuses=dict(Counter(z['status'] for z in x))
            def array(key):
                return np.array([float(r[key] or 0.) if r['status']=='seen' else 0.
                                  for r in x]).reshape(len(SEEDS),len(ORDER))
            count=array('sightings')
            for name,mask in [('all',count>0),('few',(count>0)&(count<=5)),
                              ('middle',(count>=6)&(count<=12)),('many',count>=13)]:
                if not mask.any():continue
                den=draws.mean(mask)
                use=den>0
                def stat(z):
                    avg=float(z[mask].mean())
                    samples=draws.mean(z*mask)[use]/den[use]
                    return avg,samples
                cells=[]
                for tick in TICKS:
                    for measure in ['xyz','arrival']:
                        values={}
                        contrasts={}
                        means={}
                        for method in METHODS:
                            z=array(f'{method}_{measure}_{tick}')
                            avg,reps=stat(z)
                            tail=z>.595
                            values[method]=dict(mean=avg,ci=interval(reps),above=int(tail[mask].sum()),
                                p975=float(np.quantile(z[mask],.975)),
                                seed=[float(r[q].mean()) if q.any() else None for r,q in zip(z,mask)])
                            means[method]=(avg,reps,z)
                        a,u,y=means['shared']
                        for method in ('original','masked','isolated'):
                            b,v,z=means[method]
                            diff=(y>.595).astype(int)-(z>.595).astype(int)
                            delta,samples=stat(diff)
                            contrasts[method]=dict(mean=a-b,ci=interval(u-v),above=delta,aboveCI=interval(samples))
                        cells.append(dict(measure=measure,seconds=tick/10.,values=values,contrasts=contrasts))
                panels.append(dict(speed=speed,slot=slot,byCount=name,n=int(mask.sum()),courses=int(mask.any(0).sum()),
                    statuses=statuses,defined=int(use.sum()),cells=cells))
    primary,=[c for p in panels if p['speed']==2. and p['slot']==2 and p['byCount']=='all'
               for c in p['cells'] if c['measure']=='xyz' and c['seconds']==2.]
    return dict(primary=primary,panels=panels,seconds=wall,maxAlignmentError=max(verify_errors),rows=len(records))

if __name__=='__main__':
    v=summarise()
    with (DIR/'forecasts.json').open('x',encoding='utf8') as f:
        json.dump(v,f,indent=1,allow_nan=False)
    print(v['rows'],sum(v['seconds']),v['maxAlignmentError'])
    print('mean cm',{k:round(100*t['mean'],3) for k,t in v['primary']['values'].items()})
    print('vs original',v['primary']['contrasts']['original'])
