"""Preflight. Only development data and synthetic labels before confirmation."""
from pathlib import Path
import csv,hashlib,json,tempfile
import numpy as np
import torch
from fleet import Fleet
from .baselines import build
from .split import DEV,PRIMARY
from .telemetry import collect,aggregate
from .metrics import Panel,Crossed
from .results import panel
from .deadlines import data,test as deadline_check
from .audit import audit_deadlines,verify_splits
from .sectors import ticks,split
from branches.preview_grid import distinct

def score_mockup():
    rng=np.random.default_rng(8198)
    n=149
    shape=(5,n)
    draws=Crossed(n=n,s=5,r=60)
    masks={}
    logs={}
    policies=['a','b','c','d','e','f']
    for k,name in enumerate(policies):
        ok=rng.random(size=shape)>.02*k
        tt=rng.integers(1320+k*76,1620+k*76,size=shape)*.005
        g=np.where(ok,8,rng.integers(0,8,size=shape))
        y=np.where(ok,1,3)
        p=Panel(np.stack((g,y,tt,np.full(shape,30.)),axis=-1))
        p.commands={}
        masks[name]=p
        logs[name]=list(zip(g.flatten(),y.flatten(),tt.flatten(),np.full(ok.size,4.)))
    d=data(masks,'a',draws)
    audit_deadlines(d,logs,'a',n)
    demo=panel(PRIMARY,{k:{PRIMARY:v} for k,v in masks.items()},draws,{'a':policies[1:]})
    assert demo['order'][0]=='a' and demo['scores']['a']['gates']==8.
    assert json.loads(json.dumps(demo,allow_nan=False))['paired']['a']['b']['lost']==0
    print('Synthetic comparison and independent conditional test agree.')

def telemetry():
    torch.set_num_threads(1)
    sim=Fleet()
    runs={}
    clocks={}
    for mode in ('jointactor','ppoactor','previous','mpc'):
        f=build(mode,62)
        m=f(sim,DEV[1],*PRIMARY)
        logged,row=collect(sim,f,DEV[1],*PRIMARY)
        np.testing.assert_array_equal(m,logged)
        # The raw simulator observation is float32. Parse times exactly as
        # course.emit and metrics.read_one do before testing a 1 ns tolerance.
        seconds=np.array([round(float(t),4) for t in m[:,3]])
        assert np.max(np.abs(seconds-m[:,3]))<1.e-6
        np.testing.assert_allclose(seconds*200,np.rint(seconds*200),rtol=0,atol=1.e-9)
        p=Panel(np.stack((m[:,2],m[:,1],seconds,np.ones(len(m))),axis=-1)[None].astype(float))
        z=aggregate([row],p)
        p.clock=ticks([row],p)
        clocks[mode]=p.clock[0,:,1::2].tolist()
        runs[mode]=p
        assert 0<=z['lateralPct']<=100 and 0<=z['closePct']<=100 and 0<=z['rmsStep']<=3.465
        print(mode,z['decisions'],'decisions identical outcomes',round(z['lateralPct'],3),'% at lateral limit')
    baseline='previous'
    periods=split(runs,baseline,Crossed(n=128,s=1,r=75))
    verify_splits(periods,clocks,baseline)
    assert all(p['usable']==75 for p in periods.values())
    print('Sector clocks agree with scores and telescope to the full paired differences.')
if __name__=='__main__':
    deadline_check()
    score_mockup()
    distinct()
    telemetry()
