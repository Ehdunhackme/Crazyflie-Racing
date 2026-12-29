"""Illustrate a paired 4 s outage on which waiting changed the result."""
from pathlib import Path
import json,csv
import numpy as np
from course import SEEDS
from report import read

def select():
    pairs=[]
    for seed in SEEDS:
        left,right=[read(f'blackout/{m}-{seed}.csv') for m in ('refined','recover')]
        for l,r in zip(left,right,strict=True):
            assert all(l[k]==r[k] for k in ('seed','course','start','gap','speed'))
            if l['gap']!='40' or l['result']!='3' or r['result']!='1':continue
            if int(l['no_sight_failed'])!=1:continue
            pairs.append((l,r))
    # A conditional example of the mechanism. It cannot estimate its frequency.
    assert pairs
    pairs.sort(key=lambda z:(float(z[0]['miss_margin']),int(z[0]['course']),int(z[0]['seed'])))
    return pairs[len(pairs)//2],len(pairs)

def check(traces):
    pair,n=select()
    assert len(traces)==2
    for record,clip in zip(pair,traces):
        assert (int(record['seed']),int(record['course']),int(record['start']),40)==(
            clip['policy'],clip['seed'],clip['start'],clip['span'])
        assert len(clip['motion'])==1+round(float(record['time'])*200)
        assert abs(clip['motion'][-1][0]-float(record['time']))<.00001
        assert clip['motion'][-1][16]==int(record['result'])
        assert clip['controller']==record['mode']
        assert all(x==[112*84*10] for x in clip['images'][clip['start']:clip['start']+40])
    go,wait=traces
    j=wait['waiting'].index(1)
    shared=min(j*20+1,len(go['motion']))
    pos=np.array([c['motion'][:shared] for c in traces])
    diff=np.abs(pos[0,:,1:4]-pos[1,:,1:4]).max()
    assert diff<1.e-3
    assert go['images'][:j]==wait['images'][:j]
    size=min(len(c['motion']) for c in traces)
    assert np.array_equal(*[np.array(c['motion'][:size])[:,17:] for c in traces])
    assert int(wait['rows'][-1][15])==8 and go['rows'][-1][16]==3
    return dict(eligible=n,gate=int(pair[0]['gates'])+1,trigger=j/10,course=go['seed'],seed=go['policy'],
                speed=go['speed'],start=go['start']/10,seconds=wait['motion'][-1][0],
                miss=go['motion'][-1][0],shortfall=-float(pair[0]['miss_margin']),positionGap=float(diff))

def create():
    from save_cases import Fleet,components,replay
    pair,_=select()
    traces=[]
    for row in pair:
        traces.append(replay(Fleet(),*components('refined',int(row['seed'])),row))
    summary=check(traces)
    print(summary)
    Path('waiting.json').write_text(json.dumps(traces,separators=(',',':')))

if __name__=='__main__':create()
