"""Score delayed-correction flags on ALL crossings in a fixed validation panel.

This is a passive analysis of an existing setting, selected in advance here.
The 19 known misses across five settings are a different sample.
"""
import csv,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from fleet import Fleet
from feedback import hits
from bounded.development import COLS,score
from crossgate.validation import TRIALS,groups
from crossgate.platforms import inputs,reference
from .locks import DIR
from .layouts import SEEDS
from .recovery import Variant,pilot,correction
from .reserve import required

LAGS=(0,4,6)
UNCHANGED=Variant(observer='shared',lag=-1)

def prior(seed):
    idx=groups().index(('joint','fixed',seed))
    with Path(f'crossgate/chunks/{idx:03d}.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(TRIALS)
    return {(int(r['base']),float(r['speed']),int(r['gap'])):r for r in rows}

class Counter:
    def __init__(self):
        self.data=[]
    def log(self,t,x,a,tape,braking):
        assert not braking.any() and t==len(self.data)
        flags=[required(tape,k) for k in LAGS]
        # The update is measured at states from the unaltered rollout.
        # A changed action would also change the state at the next tick.
        actions=[correction(tape,x.state[:,7],a,replace(UNCHANGED,lag=k)) for k in LAGS]
        self.data.append(np.stack([*flags,*[z.numpy() for u,z in actions],
                     *[(a[:,0]-u[:,0]).numpy() for u,z in actions]],1))
    def rows(self,m,h):
        logs=np.stack(self.data)
        t=.1*np.arange(len(logs))[:,None,None]
        remain=h[None,:,:,0]-t
        use=(remain>=.5)&(remain<=1.1)
        values=np.max(np.where(use[:,:,:,None],logs[:,:,None,:3],-1.),axis=0)
        assert np.array_equal(use.any(0),h[:,:,0]>0.)
        assert np.min(np.diff(values,axis=2))>-1.e-5
        for i,j in zip(*np.where(h[:,:,0]>0.)):
            yield [i,j+1,h[i,j,0],h[i,j,4],*values[i,j]]
    def live(self,m):
        data=np.stack(self.data)
        n=np.ceil(m[:,3].astype(float)*10-1.e-4).astype(int)
        use=np.arange(len(data))[:,None]<n
        stats=data[use]
        return [int(use.sum()),*stats[:,3:6].sum(0).tolist(),*stats[:,6:9].sum(0).tolist()]

def run():
    torch.set_num_threads(1)
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    start=time.perf_counter()
    folder=DIR/'alarms'
    folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        ref=prior(seed)
        target=folder/f'{seed}.csv'
        record=folder/f'decisions-{seed}.csv'
        if target.exists() and record.exists():continue
        assert not target.exists() and not record.exists()
        spy=Counter()
        controller=pilot(UNCHANGED,seed,spy.log)
        with target.with_suffix('.tmp').open('x',newline='') as f,record.with_suffix('.tmp').open('x',newline='') as d:
            w=csv.writer(f)
            p=csv.writer(d)
            w.writerow('seed base speed gap lane gate seconds clearance r0 r4 r6'.split())
            p.writerow('seed base speed gap decisions b0 b4 b6 cost0 cost4 cost6 elapsed'.split())
            for trial in TRIALS:
                spy.data.clear()
                meta=controller(sim,*trial)
                h=hits(sim)
                a=score(meta,h)
                b=[float(ref[trial][k]) for k in COLS]
                assert np.array_equal(a,b),(a,b)
                for row in spy.rows(meta,h):w.writerow([seed,*trial,*row])
                steps=spy.live(meta)
                assert steps[0]==a[5]
                p.writerow([seed,*trial,*steps,time.perf_counter()-start])
                f.flush()
                d.flush()
        target.with_suffix('.tmp').rename(target)
        record.with_suffix('.tmp').rename(record)
        print(seed,'verified all',len(TRIALS),'batches',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':run()
