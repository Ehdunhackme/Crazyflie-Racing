"""Regression tests on training and validation tracks only."""
import ctypes as C
import time
import numpy as np
import torch
from course import starts
from fleet import Fleet
from racer import components,deploy
from .planner import Setting,Controller

def check():
    base=1170000000
    sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    w,a,p=components('refined',62)
    span=np.full(128,16)
    args=(sim,base,starts(base),span)
    before=[]
    m,_=deploy(sim,w,a,base,.12,starts(base),span,p,
        callback=lambda t,s,g,u,k,live,act:before.append(act.clone()) if live.any() else None)
    tape=[]
    def audit(t,s,g,k,live,u):
        assert torch.isfinite(u).all() and u.abs().max()<=1+1e-6
        tape.append(u.clone())
    ref=Controller(w,a,p,Setting(bounded=False)).race(*args,audit)
    assert torch.equal(torch.stack(tape),torch.stack(before))
    assert np.array_equal(ref,m)
    print('Unbounded step reproduces all commands, events and state summaries',len(tape),flush=True)
    for cfg in (Setting(),Setting(horizon=17,speed=1.25,extra=.05)):
        tape.clear()
        tick=time.perf_counter()
        r=Controller(w,a,p,cfg).race(*args,audit)
        k=(r[:,1]==1)&(ref[:,1]==1)
        print(cfg,'finished',sum(r[:,1]==1),'of 128, mean difference in seconds',np.mean(r[k,3]-ref[k,3]),'wall',time.perf_counter()-tick,flush=True)

if __name__=='__main__':check()
