"""Post hoc replay of every miss in the six named race conditions.

Select the six rows per layout containing a specified positive peak speed.
For each miss, inspect the same seed, layout and gate in the main condition.
These are selected failures. They cannot estimate an average treatment effect.
Run --replay only after the scored CSVs exist. Default verification uses stdlib.
"""
from pathlib import Path
from math import hypot,isclose
import csv,json,sys,time

OUT=Path('miss-review.json')
MAIN=(2.,16)
def key(row):
    return (int(row['seed']),int(row['course']),float(row['speed']),int(row['gap']))

def select():
    rows={}
    for path in sorted(Path('scores').glob('refined-*.csv')):
        with path.open(newline='') as f:
            for r in csv.DictReader(f):
                k=key(r)
                if k[2]<=0:continue
                assert r['mode']=='refined' and k not in rows
                rows[k]=r
    assert len(rows)==2560*6
    misses=[x for x in sorted(rows) if rows[x]['result']=='3']
    assert all(x[2:]!=MAIN for x in misses)
    return [(rows[x],rows[(*x[:2],*MAIN)]) for x in misses]

def gate_data(flight,j):
    a=flight['attempts'][j-1]
    assert a['gate']==j
    t=a['time']
    # First and last available snapshots inside a uniform two-second history.
    hist=[p for p in a['predictions'] if t-2.<=p['t']<=t]
    for p in hist:
        r=flight['rows'][round(p['t']*10)]
        p['state']=[*r[1:4],*r[8:11]]
    # Use a common 500 ms look-ahead point, rounded backward to a control tick.
    before=[p for p in hist if p['t']<=t-.5]
    assert before and .5<=t-before[-1]['t']<.601
    z=before[-1]
    close=hist[-1]
    k=round(t*200)
    m=flight['motion'][k]
    assert abs(m[0]-t)<.002501
    return dict(speed=flight['speed'],gap=flight['span']/10,gate_time=t,
                outcome=flight['rows'][-1][16],velocity=m[8:11],dy=a['error'][0],dz=a['error'][1],
                center=a['center'],margin=a['margin'],usable_radius=a['radius'],
                tick=z['t'],age=z.get('age'),last_tick=close['t'],last_age=close.get('age'),history=hist)

def produce():
    import save_cases as sc
    start=time.perf_counter()
    sim=sc.Fleet()
    result=[]
    for miss,ref in select():
        assert miss['start']==ref['start']
        w,a,p=sc.components('refined',int(miss['seed']))
        clips=[sc.replay(sim,w,a,p,r) for r in (miss,ref)]
        gate=1+int(miss['gates'])
        assert clips[0]['motion'][0][:17]==clips[1]['motion'][0][:17]
        if miss['speed']==ref['speed']:
            # No divergence is possible before the first removed frame.
            i=int(miss['start'])
            assert clips[0]['motion'][:20*i+1]==clips[1]['motion'][:20*i+1]
            assert clips[0]['images'][:i]==clips[1]['images'][:i]
        result.append(dict(seed=int(miss['seed']),course=int(miss['course']),gate=gate,
                  start=int(miss['start'])/10,miss=gate_data(clips[0],gate),main=gate_data(clips[1],gate)))
    OUT.write_text(json.dumps(dict(cases=result,replays=len(result)*2,seconds=time.perf_counter()-start),
                              indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')

def outcomes(data):
    # The final six commands include the inspection point at 0.5–0.6 s.
    rows={k:[z[k] for z in data['cases']] for k in ('miss','main')}
    result={}
    for k,records in rows.items():
        p=[[q for q in d['history'] if q['t']>=d['tick']] for d in records]
        assert all(len(q)==6 for q in p)
        err=[hypot(*q[0]['targetError'][1:]) for q in p]
        result[k]=dict(peak_transverse_error=max(err),decisions=sum(map(len,p)),
                       saturated=sum(abs(x['command'][1])>=.99 for q in p for x in q),
                       final_saturated=sum(abs(q[-1]['command'][1])>=.99 for q in p),
                       nominal_misses=sum(x['gap']==0 and x['margin']<0 for x in records),
                       cases=len(records))
    return result

def check(show=True):
    data=json.loads(OUT.read_text())
    cases=data['cases']
    assert data['replays']==2*len(cases)>0
    for c,(r,b) in zip(cases,select(),strict=True):
        assert (c['seed'],c['course'],c['start'],c['gate'])==(int(r['seed']),int(r['course']),int(r['start'])/10,int(r['gates'])+1)
        assert b['result']=='1' and int(b['start'])==int(r['start'])
        assert abs(c['miss']['margin']-float(r['miss_margin']))<1e-6
        assert c['miss']['margin']<0<=c['main']['margin']
        assert c['miss']['usable_radius']==c['main']['usable_radius']
        for which,source in [('miss',r),('main',b)]:
            d=c[which]
            assert d['speed']==float(source['speed']) and d['gap']==int(source['gap'])/10
            assert d['outcome']==int(source['result'])
            assert d['gate_time']<=float(source['time'])+.0001
            assert isclose(hypot(d['dy'],d['dz'])+d['margin'],d['usable_radius'],abs_tol=1e-6)
            assert .5<=d['gate_time']-d['tick']<.601
            for p in d['history']:
                assert len(p['state'])==6 and len(p['command'])==3
                if 'age' in p:
                    assert 0<=p['age']<=p['t']+.01
                    for item,err in [('target','targetError'),('forecast','error')]:
                        assert max(abs(x-y-z) for x,y,z in zip(p[item],d['center'],p[err],strict=True))<1e-6
            h=next(p for p in d['history'] if p['t']==d['tick'])
            if show:print(c['course'],c['gate'],which,'at %.3fs, margin %+.3fm, forward %.3fm/s' %
                       (d['gate_time'],d['margin'],d['velocity'][0]),'age',d['age'],
                       'target error %.3fm' % hypot(*h['targetError'][1:]) if 'age' in h else 'unseen')
    if show:print('Final six commands',outcomes(data))
    return data

if __name__=='__main__':
    if '--replay' in sys.argv:produce()
    print('Checked',len(check()['cases']),'misses and their paired finishes.')
