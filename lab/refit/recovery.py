"""Pace intervention on a frozen policy. Same current observations as the pilot."""
from dataclasses import dataclass,replace
import numpy as np
import torch
from bounded.decide import selected
from branches.lineage import fetch,CONTROL
from branches.student import innovation
from branches.track import PREVIEWS
from branches.train_data import reset_state,measure,step
from branches.lookahead import rollout,adjust
from crossgate.observer import Filter
from crossgate.pilot import readout
from crossgate.finish import project,sprint
from crossgate.pace import faster
from pilot import C,physics
from .stream import Refine,load_gain
from .reserve import required
from .pace import reference

@dataclass(frozen=True)
class Variant:
    actor:str='joint'
    observer:str='learned'
    lag:int=4       # -1 disables the new brake
    factor:float=1. # 1 restores the unmodified progress incentive
    weight:float=18.
    scale:float=1.  # 0 leaves only the nominal steering challenge
    lo:float=.24
    high:float=.44
    stale_only:bool=False
    guard:bool=False

def correction(tape,v,u,rule):
    """Scale a speed correction by delayed steering pressure."""
    if rule.lag<0:return u,torch.zeros(len(v),dtype=torch.bool)
    need=torch.as_tensor(required(tape,rule.lag,rule.scale),dtype=v.dtype)
    pressure=((need-rule.lo)/(rule.high-rule.lo)).clamp(0.,1.)
    # There must be a future plane to affect in the forecast.
    pressure*=((tape.t.amax(1)-.2)/.25).clamp(0.,1.)
    age=tape.age[:,0]
    stale=((age-.2)/.45).clamp(0.,1.)*tape.seen[:,0]
    if rule.stale_only:pressure*=stale
    speed=3.45-2.1*stale
    cap=(.075+.65*(speed-v)).clamp(-.68,.64)
    delta=pressure*(u[:,0]-cap).clamp_min(0.)
    out=u.clone()
    out[:,0]-=delta
    return out,delta>0.

@torch.no_grad()
def act(lib,world,net,x,bias,rule):
    cfg=PREVIEWS['common']
    tail=rule.weight>0. and bool((x.passed>=6).any())
    storage=replace(cfg,linearize=1.e10) if tail else cfg
    tape=rollout(lib,world,net,x,bias,storage)
    plan=faster(cfg,tape,x.passed,'fixed')
    plan=reference(cfg,plan,tape,rule)
    request,_=adjust(tape,x.state,x.passed,plan,lib)
    a=project(lib,net,x.state,request,cfg)
    offered=accepted=torch.zeros(len(a),dtype=torch.bool)
    if tail:a,offered,accepted=sprint(lib,net,x,bias,cfg,tape,a,rule.weight)
    limited,active=correction(tape,x.state[:,7],a,rule)
    if active.any():
        # Apply the original actuator checks to every changed command.
        a=torch.where(active[:,None],project(lib,net,x.state,limited,cfg),a)
    return a,tape,offered,accepted,active

def estimator(spec,seed):
    arm=spec.actor
    label='fixed' if arm in CONTROL else selected('branches/choices.json',arm)
    raw,net=fetch(arm,seed,label)
    assert spec.observer in ('original','shared','history','learned')
    head=readout('trained','shared',seed) if spec.observer!='original' else None
    gain=load_gain('trained',seed) if spec.observer=='learned' else None
    def start():
        if not head:return raw
        return Filter(raw,head) if spec.observer=='shared' else Refine(raw,head,gain)
    return start,net

def pilot(spec,seed,trace=None):
    assert -1<=spec.lag<=17 and spec.factor>=0. and 0.<=spec.scale<=2.
    assert 0.<=spec.lo<spec.high
    begin,net=estimator(spec,seed)
    @torch.no_grad()
    def execute(sim,b,v,g):
        sim.lib.set_gate_speed(C.c_double(v))
        h=reset_state(sim,b,g)
        world=begin()
        bias=h.previous.clone()
        prediction=None
        stats=np.zeros(3,dtype=np.int64)
        for t in range(200):
            x=measure(sim,world,h)
            bias=innovation(bias,x.state,prediction)
            a,tape,offer,accepted,active=act(sim.lib,world,net,x,bias,spec)
            live=sim.meta[:,1]==0
            stats+=torch.stack((offer,accepted,active),1)[live].sum(0).numpy()
            if trace is not None:trace(t,x,a,tape,active)
            prediction=physics(x.state,a,sim.lib)
            h=step(sim,x,a)
            if sim.meta[:,1].all():break
        execute.info=stats.tolist()
        return sim.meta.copy()
    return execute
