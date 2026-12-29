"""Paired orthogonal exploration through the complete 200 Hz race.

Call from the project root. All actors use matching initializations from
their own earlier searches, the same perturbations, layouts and score.
"""
import argparse
import csv
import time
from pathlib import Path
import numpy as np
from .development import METHODS,FAST,DIR,Controller,Fleet,params,prior,score,KEYS,COLS,components,evaluate
from .split import TRAIN,SEEDS
from feedback import LOW,HIGH,CENTER,SCALE
STEPS=32
CHECKPOINTS=(0,8,16,24,32)
# One batch of 128 distinct layouts, sampled with both signs per iteration.
SCHEDULE=((2.,16),(2.,20),(1.5,16),(2.,16),(2.,0),(2.,20),(1.,16),(2.,16))

def orthogonal(rng):
    # Haar frames with independent chi lengths give marginally Gaussian rows.
    # Each 16-lane block has its own orthogonal basis.
    d=len(KEYS)
    assert d==16
    q,r=np.linalg.qr(rng.normal(size=(128//d,d,d)))
    row=(q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[:,None,:]).reshape(128,d)
    return row*np.sqrt(rng.chisquare(d,size=(128,1)))

def loss(m,h):
    good=m[:,1]==1
    nominal=np.where(good,m[:,3],11.+.55*(8-m[:,2])).astype(float)
    reach=h[:,:,0]>0
    d=h[:,:,4] # actual extra clearance beyond 10 cm, scored after termination
    charge=(np.logaddexp(0,20*(.31-d))*reach).sum(axis=1)/20
    worst=np.where(reach,d,1.).min(axis=1)
    tail=np.logaddexp(0,32*(.14-worst))/32
    return nominal+14.*charge+28.*tail

def path(mode,seed):
    return DIR/'training'/f'{mode}-{seed}.csv'

def start(mode,seed):
    return prior(mode,seed,18)

def gradients(rng,theta,step,trial):
    eps=orthogonal(rng)
    t=step/(STEPS-1)
    sigma=.26-.16*t
    scores=[]
    measurements=[]
    for sign in (1,-1):
        m,h=trial(params(theta+sign*sigma*eps))
        scores.append(loss(m,h))
        measurements.append(score(m,h))
    plus,minus=scores
    gap=plus-minus
    grad=(gap.clip(-2.,2.)[:,None]*eps).mean(axis=0)/(2*sigma)
    assert np.isfinite(grad).all()
    return grad,[sigma,int((np.abs(gap)>2.).sum()),np.mean(scores),float(np.linalg.norm(grad))],measurements

def train(sim,mode,seed):
    t0=time.perf_counter()
    folder=path(mode,seed)
    if folder.exists():
        assert len(list(csv.DictReader(folder.open())))==2*STEPS
        return
    folder.parent.mkdir(exist_ok=True)
    rng=np.random.default_rng(67211+seed)
    w,net,_=components(mode,seed)
    theta=start(mode,seed)
    m,v=np.zeros_like(theta),np.zeros_like(theta)
    with folder.with_suffix('.tmp').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['mode','seed','step','base','speed','gap','sigma','clipped','loss','gradient','sign',*COLS,'wall',*KEYS])
        for j in range(STEPS):
            b=TRAIN[j]
            speed,span=SCHEDULE[j%len(SCHEDULE)]
            trial=lambda p:evaluate(sim,Controller(w,net,p,FAST),b,speed,span)
            g,stats,metrics=gradients(rng,theta,j,trial)
            m=.8*m+.2*g
            v=.95*v+.05*g*g
            lr=.077*(1.-.68*j/(STEPS-1))
            theta-=lr*(m/(1-.8**(j+1)))/(np.sqrt(v/(1-.95**(j+1)))+1.e-4)
            theta=np.clip(theta,np.maximum(-2.5,(LOW-CENTER)/SCALE),np.minimum(2.5,(HIGH-CENTER)/SCALE))
            wall=time.perf_counter()-t0
            for sign,rec in zip((1,-1),metrics):
                out.writerow([mode,seed,j+1,b,speed,span,*stats,sign,*rec,wall,*theta])
            f.flush()
            if j+1 in CHECKPOINTS:
                print(mode,seed,j+1,'loss',round(stats[2],3),'wall',round(wall,2),flush=True)
    folder.with_suffix('.tmp').replace(folder)

def coefficients(mode,seed,j):
    if j=='selected':return prior(mode,seed,None)
    if j==0:return start(mode,seed)
    assert j in CHECKPOINTS
    with path(mode,seed).open() as stream:
        records=list(csv.DictReader(stream))
    rows=[r for r in records if int(r['step'])==j]
    assert len(rows)==2 and [int(r['sign']) for r in rows]==[1,-1]
    t=np.array([[float(r[k]) for k in KEYS] for r in rows])
    assert np.isfinite(t).all() and np.array_equal(t[0],t[1])
    return t[0]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args=p.parse_args()
    sim=Fleet()
    for seed in args.seeds:
        for name in args.modes:train(sim,name,seed)
