"""Inspect the complete 15 paired training histories before selection."""
import csv,json,math
from pathlib import Path
from .lock import freeze,verify
from .split import check,SEEDS,TRAIN
from .learn import METHODS,STEPS,SCHEDULE,CHECKPOINTS,path,coefficients,KEYS

def report():
    verify('fit')
    stats={}
    files=[]
    for mode in METHODS:
        seconds=actions=starts=clipped=0
        for seed in SEEDS:
            p=path(mode,seed)
            with p.open(newline='') as f:rows=list(csv.DictReader(f))
            assert len(rows)==2*STEPS
            prev=0
            for i in range(STEPS):
                a,b=rows[2*i:2*i+2]
                v,q=SCHEDULE[i%len(SCHEDULE)]
                for sign,r in zip((1,-1),(a,b)):
                    assert all(math.isfinite(float(x)) for k,x in r.items() if k!='mode')
                    assert r['mode']==mode and int(r['seed'])==seed
                    assert (int(r['step']),int(r['base']),int(r['sign']))==(i+1,TRAIN[i],sign)
                    assert (float(r['speed']),int(r['gap']))==(v,q)
                    assert int(r['n'])==128 and float(r['wall'])>prev
                    actions+=int(r['decisions'])
                    starts+=int(r['n'])
                assert all(a[k]==b[k] for k in ['sigma','clipped','loss','gradient','wall',*KEYS])
                assert abs(float(a['sigma'])-(.26-.16*i/(STEPS-1)))<1.e-9
                clipped+=int(a['clipped'])
                prev=float(a['wall'])
            for j in CHECKPOINTS:assert len(coefficients(mode,seed,j))==16
            files.append(p)
            seconds+=prev
        assert starts==8192*len(SEEDS)
        stats[mode]=dict(updates=STEPS*len(SEEDS),n=starts,steps=actions,clipped=clipped,wall=seconds)
        print(mode,starts,actions,clipped,round(seconds,2))
    return stats,files

if __name__=='__main__':
    check()
    stats,files=report()
    dst=Path('bounded/updates.json')
    with dst.open('x') as f:json.dump(stats,f,indent=1)
    freeze('feedback',[dst,'bounded/fit.json','bounded/check_fit.py',*files])
