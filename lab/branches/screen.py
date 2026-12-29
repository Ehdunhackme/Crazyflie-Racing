"""Pilot scores. Restricted to the five earlier development blocks."""
import argparse,csv,json,time
import numpy as np
import torch
from .courses import PILOT,starts
from .warm import DIR,SCREENS,Student,scores
from .authority import Limit
from pilot import weights,load_world,C
from fleet import Fleet
from feedback import hits

def run(name,mode,seed=62,parent='imitate'):
    folder=DIR/'pilot'
    dest=folder/f'screen-{name}-{mode}-{seed}.csv'
    current=folder/f'{name}-{parent}-{mode}-{seed}'
    assert (current/'finished.json').exists()
    models={int(f.stem.split('-')[-1]):f for f in current.glob('policy-*.pt')}
    base=folder/f'{parent}-{seed}'/'residual.pt'
    todo=[('student',None),('warm',base),*((str(j),m) for j,m in sorted(models.items()))]
    torch.set_num_threads(1)
    w=load_world(weights(seed))
    student=Student(seed,parent)
    strength=json.loads((current/'finished.json').read_text()).get('strength',0.)
    student.limit=Limit(strength=strength)
    sim=Fleet()
    begin=time.perf_counter()
    with dest.open('x',newline='') as f:
        wr=csv.writer(f)
        for j,(tag,p) in enumerate(todo):
            if p:student.residual.load_state_dict(torch.load(p,weights_only=True))
            rows=[]
            for i,(b,v,q) in enumerate(SCREENS):
                assert b in PILOT
                meta=student.race(sim,w,b,v,q)
                rows.append(meta)
                h=hits(sim)
                margin=h[:,:,4][h[:,:,0]>0]
                counters=scores([meta])
                if not (i+j):wr.writerow(['method','step','seed','base','speed','gap',*counters,'lt05','lt10','lt20','min','p01','wall'])
                wr.writerow([mode,tag,seed,b,v,q,*counters.values(),int((margin<.05).sum()),int((margin<.10).sum()),
                    int((margin<.20).sum()),margin.min(),np.quantile(margin,.01),time.perf_counter()-begin])
                f.flush()
            summary=scores(rows)
            print(tag,summary['gates'],summary['finish'],round(summary['seconds'],4),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--mode',default='joint')
    p.add_argument('--seed',type=int,default=62)
    args=p.parse_args()
    run(args.name,args.mode,args.seed)
