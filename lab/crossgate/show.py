"""Median completion and a deterministic diagnostic example on held layouts.

No chase for a photogenic run. Select a clock rank (or margin rank for
a failure) before capturing any video. Pass the recorded sensor stream and
body poses to the same replay code as the earlier experiment.
"""
import csv,json
from pathlib import Path
import torch
from course import starts
from bounded import capture
from bounded.player import page
from bounded.capture import confirm
from fleet import Fleet
from .layouts import SEEDS,TEST,PRIMARY
from .logs import RACES,ORDER
from .policy import make
from .start import dependencies
from .seal import DIR,h

NAMES={
    'shared':'Paired RL + shared gates','motion':'BPTT + shared gates','policy':'PPO + shared gates',
    'original':'Original gate decoder','isolated':'Isolated retrain','masked':'Context masked',
    'old':'Earlier joint controller','oldmotion':'Earlier BPTT controller','oldpolicy':'Earlier PPO controller',
    'noend':'No finish term','noearly':'No early speedup','neither':'Both speedups off',
    'residual':'Paired RL alone','mpc':'MPC','reliable':'MPC, slower','swapwarm':'Imitation + shared gates',
    'ppoactor':'PPO','bpttactor':'BPTT','jointactor':'Prior joint actor','dreamer':'DreamerV3'
}

def candidates(doc,v,q,method):
    rows={}
    for seed in SEEDS:
        path=RACES/f'{method}-{seed}.csv'
        assert h(path)==json.loads(path.with_suffix('.json').read_text())['digest']
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                if (float(row['speed']),int(row['gap']))!=(v,q):continue
                key=(int(row['course']),seed)
                assert key not in rows and int(row['seed'])==seed and row['mode']==method
                rows[key]=row
    assert len(rows)==len(ORDER)*len(SEEDS)
    return rows

def select(doc,failure=False):
    primary=doc['main']
    for v,q in ((PRIMARY,(2.,20)) if failure else (PRIMARY,)):
        rows=candidates(doc,v,q,primary)
        if failure:
            pool=sorted((float(r['miss_margin']),*k) for k,r in rows.items() if r['result']=='3')
        else:
            pool=sorted((float(r['time']),*k) for k,r in rows.items() if r['result']=='1')
        if pool:break
    if not pool:
        assert failure
        return None
    j=(len(pool)-1)//2
    t,c,s=pool[j]
    b,=[b for b in TEST if 0<=c-b<=7211*127 and (c-b)%7211==0]
    lane=(c-b)//7211
    cut=int(starts(b)[lane])
    items={}
    titles={}
    for label,title in NAMES.items():
        role=doc['aliases'].get(label)
        if role in items or role is None:continue
        if [v,q] not in doc['plans'][role]['cells']:continue
        items[role]=candidates(doc,v,q,role)[c,s]
        assert int(items[role]['start'])==cut
        titles[role]=title
    assert next(iter(items))==primary
    return dict(primary=primary,course=c,seed=s,base=b,lane=lane,speed=v,gap=q,start=cut,
        statistic='miss_margin' if failure else 'time',value=t,candidates=len(pool),
        rank=j+1,records=items,titles=titles)

def source(doc,failure):
    root=DIR/('miss' if failure else 'demo')
    if root.is_dir():
        old=json.loads((root/'example.json').read_text())
        assert old==select(doc,failure)
        return old,root
    example=select(doc,failure)
    if example is None:return None,root
    root.mkdir()
    with (root/'example.json').open('x',encoding='utf8') as f:
        json.dump(example,f,indent=1,allow_nan=False)
    return example,root

def collect(sim,doc,example,folder):
    e=example
    for name,entry in e['records'].items():
        path=folder/(name+'.json')
        title=e['titles'][name]
        if path.exists():
            clip=json.loads(path.read_text())
        else:
            fn=make(doc['plans'][name]['spec'],e['seed'])
            # The shared recorder uses a display label lookup. Restore
            # its local labels before validating the result.
            old=capture.LABELS.copy()
            try:
                capture.LABELS[name]=title
                clip=capture.record(sim,fn,name,e['base'],e['lane'],e['seed'],e['speed'],e['gap'])
            finally:
                capture.LABELS.clear()
                capture.LABELS.update(old)
            confirm(clip,entry)
            with path.open('x',encoding='utf8') as f:
                json.dump(clip,f,separators=(',',':'),allow_nan=False)
        assert clip['label']==title
        confirm(clip,entry)
        print(name,entry['time'],entry['gates'],flush=True)
        yield clip

def run(failure=False,output=None):
    torch.set_num_threads(1)
    sim=Fleet()
    doc=dependencies(sim)
    example,root=source(doc,failure)
    if example is None:
        print('No gate miss to show in either condition.')
        return
    print(example['statistic'],example['rank'],example['candidates'],example['value'])
    runs=list(collect(sim,doc,example,root))
    reason=('I sorted the shared pilot’s gate misses by signed clearance and picked the lower median.'
            if failure else 'I sorted the shared pilot’s successful finishes by time and picked the lower median.')
    reason+=' All other pilots fly that same draw. The two updated baselines get the same gate model, with their own steering and pace settings.'
    dest=Path(output or ('miss-gate.html' if failure else 'shared.html'))
    page(runs,dest,reason)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--miss',action='store_true')
    p.add_argument('--output')
    a=p.parse_args()
    run(a.miss,a.output)
