"""Postprocess the current command once. No true gate or simulator labels."""
import numpy as np
import torch
from refit.recovery import act,estimator
from crossgate.finish import project
from branches.track import PREVIEWS
from branches.train_data import reset_state,measure,step
from branches.student import innovation
from pilot import C,physics
from .filter import change,costs

def choose(lib,net,x,a,tape,rule):
    option,active,lines,before=change(tape,a,rule)
    used=np.zeros_like(active)
    if not active.any():return a,active,used
    proposed=project(lib,net,x.state,a.new_tensor(option),PREVIEWS['common'])
    prev,next_loss=costs(tape,a,proposed,rule,lines,before)
    used=active&(next_loss+1.e-10<prev)
    return torch.where(torch.as_tensor(used)[:,None],proposed,a),active,used

def policy(spec,seed,rule,trace=None):
    init,net=estimator(spec,seed)
    @torch.no_grad()
    def race(sim,b,v,g):
        sim.lib.set_gate_speed(C.c_double(v))
        prev=reset_state(sim,b,g)
        world=init()
        bias=prev.previous.clone()
        prediction=None
        stats=np.zeros(4)
        for t in range(200):
            x=measure(sim,world,prev)
            bias=innovation(bias,x.state,prediction)
            a,tape,_,_,_=act(sim.lib,world,net,x,bias,spec)
            modified,eligible,used=choose(sim.lib,net,x,a,tape,rule)
            live=sim.meta[:,1]==0
            stats+=np.array([live.sum(),eligible[live].sum(),used[live].sum(),
                float((modified-a)[live].square().sum())])
            if trace is not None:trace(t,x,a,tape,modified)
            prediction=physics(x.state,modified,sim.lib)
            prev=step(sim,x,modified)
            if sim.meta[:,1].all():break
        race.info=stats.tolist()
        return sim.meta.copy()
    return race
