"""Check replay bit for bit on the standard and snapshot simulator."""
import ctypes as C
import numpy as np
import torch
from .sim import Branch
from .courses import PILOT,starts,check
from .train_data import reset_state,measure,step
from feedback import hits
from fleet import Fleet
from racer import components

def equal(one,two):
    assert len(one)==len(two)
    for x,y in zip(one,two):
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x,y)

def inspect(sim):
    return (sim.dump().numpy(),sim.obs.copy(),sim.meta.copy(),hits(sim),sim.photo(17)[0])

def run():
    check()
    sim=Branch()
    world,net,_=components('refined',62)
    old=Fleet()
    def block(sim,tape):
        for u in tape:sim.advance(u,False)
        return inspect(sim)
    for case,b in enumerate(PILOT[:2]):
        for s in (old,sim):
            s.lib.set_gate_speed(C.c_double(2.))
            state=reset_state(s,b,16)
        sim.save()
        offset=0
        for j in range(9):
            commands=[]
            for i in range(10):
                sample=measure(sim,world,state)
                with torch.no_grad():a=net(sample.feature).clamp(-1,1)
                commands.append(a.clone())
                state=step(sim,sample,a)
            expected=inspect(sim)
            equal(block(old,commands),expected)
            sim.restore()
            changed=block(sim,[-commands[0],*commands[1:]])
            if j<5:assert not np.array_equal(changed[0],expected[0])
            sim.restore()
            equal(block(sim,commands),expected)
            sim.save()
            offset+=10
        print('identical at',offset,'ticks, 128 lanes, scenario',case)
    sim.close()
if __name__=='__main__':run()
