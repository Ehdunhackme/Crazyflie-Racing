"""Small targeted pilot on old development courses, separate from selection."""
import csv
import ctypes as C
from pathlib import Path
from time import perf_counter
from dataclasses import replace
import numpy as np
from course import starts,SEEDS
from racer import ROLES,components
from fleet import Fleet
from feedback import hits,params,KEYS
from .planner import Controller,Setting

DIR=Path('bounded')
METHODS=('refined','awaremotion','awareppo')

def prior(mode,seed,step=18):
    path=Path(f'{ROLES[mode]}-{seed}')
    if step is None:return np.load(path/'selected.npy',allow_pickle=False)
    with (path/'validation.csv').open() as f:
        row,=[z for z in csv.DictReader(f) if int(z['step'])==step]
    return np.array([float(row[j]) for j in KEYS])

def evaluate(sim,model,base,speed,gap):
    sim.lib.set_gate_speed(C.c_double(speed))
    m=model.race(sim,base,starts(base),np.full(128,gap))
    h=hits(sim)
    assert np.isfinite(m).all() and np.isfinite(h).all() and (m[:,1]>0).all()
    return m,h

def score(m,h):
    ok=m[:,1]==1
    times=m[ok,3].astype(float)
    c=h[:,:,4][h[:,:,0]>0]
    return [len(m),int(ok.sum()),int(m[:,2].sum()),int((m[:,1]==2).sum()),int((m[:,1]==3).sum()),
        int(np.ceil(m[:,3]*10.-1.e-4).sum()),times.sum(),np.quantile(times,.9),c.min(),np.quantile(c,.01),
        int((c<.05).sum()),int((c<.10).sum()),int((c<.2).sum())]

COLS=['n','finish','gates','bounds','miss','decisions','time','p90','min','p01','lt05','lt10','lt20']

FAST=Setting(horizon=17,speed=1.25,extra=.05)
PROBE=dict(old=(Setting(bounded=False),None),box=(Setting(),None),
           horizon=(Setting(horizon=17),None),pace=(Setting(speed=1.25,extra=.05),None),
           faster=(FAST,None),clipped=(replace(FAST,bounded=False),None),
           warm=(FAST,18),attack=(replace(FAST,boost=.08),18))
SCREENS=[(62,1170000000,2.,16),(64,1100000000,2.,20),(65,1172000000,2.,16),
         (63,1102000000,2.,20),(66,1174000000,1.5,16)]
def run():
    sim=Fleet()
    path=DIR/'pilot.csv'
    t=perf_counter()
    with path.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','candidate','seed','base','speed','gap',*COLS,'wall'])
        for mode in METHODS:
            keys=PROBE if mode=='refined' else ('old','faster','warm','attack')
            for name in keys:
                cfg,step=PROBE[name]
                data=[]
                for seed,base,speed,span in SCREENS:
                    world,a,p=components(mode,seed)
                    if step is not None:p=params(prior(mode,seed,step))
                    m,h=evaluate(sim,Controller(world,a,p,cfg),base,speed,span)
                    z=score(m,h)
                    w.writerow([mode,name,seed,base,speed,span,*z,perf_counter()-t])
                    f.flush()
                    data.append(z)
                s=np.array(data).sum(0)
                print(mode,name,int(s[1]),int(s[2]),round(s[6]/s[1],4),'tight',*s[-3:].astype(int),flush=True)
if __name__=='__main__':run()
