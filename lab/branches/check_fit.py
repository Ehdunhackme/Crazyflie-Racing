"""Verify the training lineage before ranking any checkpoints."""
import argparse,csv,json,math
from pathlib import Path
from bounded.lock import freeze,verify
from .manifest import WARM as PARENTS,ARMS
from .warm import DIR,WARM,SEEDS,COLLECT,SCHEDULE
from .train import PANEL,NROUNDS

def log(path,filename,n,steps):
    record=json.loads((path/'finished.json').read_text())
    with (path/filename).open(newline='') as f:data=list(csv.DictReader(f))
    assert len(data)==record['steps']==steps
    for j,d in enumerate(data,1):
        for k,q in list(d.items())[1:]:
            if q:assert math.isfinite(float(q)),(path,k,j)
        speed,span=(SCHEDULE if filename=='train.csv' else PANEL)[(j-1)%len(SCHEDULE if filename=='train.csv' else PANEL)]
        base=COLLECT[j-1+(0 if filename=='train.csv' else WARM)]
        assert (int(d['step']),int(d['base']),float(d['speed']),int(d['gap']))==(j,base,speed,span)
        assert int(d['n'])==n and (j==1 or float(data[j-2]['elapsed'])<float(d['elapsed']))
        assert 8*int(d['finish'])<=int(d['gates'])<=8*n-(n-int(d['finish']))
    assert float(data[-1]['elapsed'])<=record['elapsed']
    return record,data

def warm():
    verify('actors')
    occupied=['bounded/actors.json','branches/check_fit.py']
    time=actions=labels=0
    for parent in PARENTS:
        for seed in SEEDS:
            folder=DIR/'warm'/f'{parent}-{seed}'
            record,data=log(folder,'train.csv',128,WARM)
            assert (record['parent'],record['seed'],record['updates'])==(parent,seed,256*WARM)
            assert all(int(d['updates'])==256 for d in data)
            labels+=sum(int(d['decisions']) for d in data)
            actions+=sum(int(d['n']) for d in data)
            time+=record['elapsed']
            occupied.extend(folder/p for p in ['finished.json','residual.pt','train.csv'])
    print('warm',actions,labels,time)
    return occupied

def trained():
    verify('warm')
    files=['bounded/warm.json']
    outline={}
    for arm,(parent,method) in ARMS.items():
        t=0.
        counters={}
        sse={}
        def add(key,val):counters[key]=counters.get(key,0)+int(val)
        for seed in SEEDS:
            folder=DIR/'trained'/f'{parent}-{method}-{seed}'
            ppo=method=='ppo'
            record,data=log(folder,'log.csv',512 if ppo else 128,NROUNDS)
            t+=record['elapsed']
            assert (record['parent'],record['mode'],record['seed'],record['strength'])==(parent,method,seed,.45)
            for j,d in enumerate(data):
                assert all(d[k]=='' for k in d if k.startswith('dev_'))
                assert (float(d['drive']),float(d['anchor']),float(d['strength']))==(.55,3.6,.45)
                for key in ('n','decisions','gates','finish'):add(key,d[key])
                if ppo:
                    assert int(d['repeats'])==4 and int(d['updates'])>0
                    add('updates',d['updates'])
                    continue
                assert int(d['progress'])==1 and float(d['factor'])==float(d['pulse'])==.5
                assert int(d['offset'])==(j*3+j//8)%8
                assert int(d['extra'])<=24*int(d['pairs'])
                for key in ('pairs','extra','clamped','flips','nearFlips','identical','signal'):add(key,d[key])
                if j>0:
                    for key in ('axial_sign','held_n','held_sign'):add(key,d[key])
                    for key in ('held_sse','held_zero','axial_sse'):sse[key]=sse.get(key,0.)+float(d[key])
                else:assert float(d['held_sse'])==float(d['held_zero'])
            files.extend(folder/p for p in ['finished.json','log.csv',*(f'policy-{j}.pt' for j in range(4,17,4))])
            if not ppo:files.append(folder/'slope.pt')
        counters['steps']=counters['decisions']+counters.get('extra',0)
        if not ppo:
            sse['errorReduction']=1.-sse['held_sse']/sse['held_zero']
            sse['signRate']=counters['held_sign']/counters['held_n']
        outline[arm]=dict(parent=parent,mode=method,wall=t,**counters,**sse)
        print(arm,round(t,2),counters['steps'],sse.get('errorReduction'))
    return files,outline

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=('warm','updates','check'))
    args=p.parse_args()
    if args.which=='warm':freeze('warm',warm())
    elif args.which=='updates':
        files,outline=trained()
        f=DIR/'updates.json'
        with f.open('x') as h:json.dump(outline,h,indent=1)
        freeze('updates',files+[f])
    else:
        warm()
        _,out=trained()
        verify('updates')
        assert out==json.loads((DIR/'updates.json').read_text())
