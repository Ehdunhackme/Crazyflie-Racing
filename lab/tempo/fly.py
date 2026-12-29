"""A high-level pace action on top of the same closed-loop planner."""
import numpy as np
import torch
from pilot import physics,C
from branches.train_data import measure,reset_state,step
from branches.student import innovation
from refit.recovery import estimator,act
from .command import SIZE,WIDTH,features,pulse

def choose(net,x,tape,action,bias,amount=SIZE,threshold=.005):
    gate=(tape.seen>.5).all(1)&(tape.age[:,0]<=.20001)
    if net is None:
        return amount*gate.float()
    q=net(features(x,tape,action,bias))
    q[:,1]=torch.where(gate,q[:,1],-torch.inf)
    best,code=torch.max(q,1)
    return amount*(best>threshold).float()*(code.float()*2.-1.)

def pilot(spec,seed,value,size=SIZE,period=3,threshold=.005):
    assert period>=WIDTH and 0.<=size<=SIZE
    init,net=estimator(spec,seed)
    @torch.no_grad()
    def run(sim,b,v,g):
        sim.lib.set_gate_speed(C.c_double(v))
        prev=reset_state(sim,b,g)
        world=init()
        bias=prev.previous.clone()
        estimate=None
        sums=np.zeros(6)
        for t in range(200):
            x=measure(sim,world,prev)
            bias=innovation(bias,x.state,estimate)
            a,tape,*_=act(sim.lib,world,net,x,bias,spec)
            live=torch.from_numpy(sim.meta[:,1]==0)
            eligible=live&(x.passed<6)
            if t%period==0:
                amount=choose(value,x,tape,a,bias,size,threshold)
                amount*=eligible
                sums[0]+=int(eligible.sum())
                sums[1]+=int((amount>0.).sum())
                sums[2]+=int((amount<0.).sum())
            if t%period<WIDTH:
                amount*=eligible
                u=pulse(sim.lib,net,x,a,amount)
            else:u=a
            change=u-a
            sums[3]+=int((change.abs().amax(1)>1.e-5).sum())
            sums[4]+=float(change[:,0].sum())
            sums[5]+=int(live.sum())
            estimate=physics(x.state,u,sim.lib)
            prev=step(sim,x,u)
            if sim.meta[:,1].all():break
        run.info=sums.tolist()
        return sim.meta.copy()
    return run
