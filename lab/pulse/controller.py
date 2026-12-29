"""Trainable two-tick pace option on top of each nominated actor."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from branches.student import innovation
from branches.train_data import reset_state,measure,step
from pilot import C,physics
from refit.recovery import act,estimator
from refit.validation import policy
from refit.controller import make as prior
from steering.filter import Filter
from steering.policy import choose as steer
from tempo.command import SIZE,WIDTH,Advantage,pulse
from tempo.fly import choose
from .rule import blocked

HOME=Path('pulse')
PERIOD=3
FIELDS=('eligible','throttle','slow','blocked','changed','steerCheck','steered','decisions')

@dataclass(frozen=True)
class Option:
    actor:str='joint'
    source:str='guarded'
    forward:str='learned'
    room:bool=False
    turn:bool=False

def load(spec,seed):
    if spec.forward in ('fixed','off'):return None
    assert spec.forward in ('learned','positive')
    net=Advantage()
    p=HOME/'trained'/f'{spec.actor}-{seed}'/'selected.pt'
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False)

class Controller:
    """Reset between races. Persistent state is limited to the pulse request and tick."""
    def __init__(self,lib,spec,base,net,value,world):
        self.lib=lib
        self.spec=spec
        self.base=base
        self.net=net
        self.value=value
        self.world=world
        self.t=0
        self.amount=None
        self.limits=Filter(lag=1)

    @torch.no_grad()
    def __call__(self,x,bias,live=None):
        a,tape,offered,accepted,brake=act(self.lib,self.world,self.net,x,bias,self.base)
        slot=self.t%PERIOD
        self.t+=1
        allow=x.passed<6
        if live is not None:allow&=live
        zero=torch.zeros_like(allow)
        new=up=down=stop=zero
        u=a
        if self.spec.forward!='off' and slot<WIDTH:
            if slot==0:
                self.amount=choose(self.value,x,tape,a,bias,SIZE,.005)
                if self.spec.forward=='positive':self.amount.clamp_(min=0.)
                self.amount*=allow
                new=allow
                up=self.amount>0.
                down=self.amount<0.
            self.amount*=allow
            u=pulse(self.lib,self.net,x,a,self.amount)
            if self.spec.room:
                stop=blocked(tape,u,self.amount,slot==0)
                u=torch.where(stop[:,None],a,u)
                self.amount[stop]=0.
        changed=(u-a).abs().amax(1)>1.e-5
        check=used=zero
        if self.spec.turn:
            # Apply the first-command steering check after resolving pace.
            u,which,updated=steer(self.lib,self.net,x,u,tape,self.limits)
            check,used=torch.from_numpy(which),torch.from_numpy(updated)
        self.flags=torch.stack((new,up,down,stop,changed,check,used,~zero,offered,accepted,brake),1)
        return u,a,tape

def pilot(spec,seed,trace=None):
    base=policy(spec.actor,spec.source)
    init,net=estimator(base,seed)
    value=load(spec,seed)
    @torch.no_grad()
    def fly(sim,b,v,g):
        sim.lib.set_gate_speed(C.c_double(v))
        prev=reset_state(sim,b,g)
        world=init()
        ctrl=Controller(sim.lib,spec,base,net,value,world)
        bias=prev.previous.clone()
        estimate=None
        total=torch.zeros(len(FIELDS)+3,dtype=torch.long)
        for t in range(200):
            x=measure(sim,world,prev)
            bias=innovation(bias,x.state,estimate)
            live=torch.as_tensor(sim.meta[:,1]==0)
            u,original,tape=ctrl(x,bias,live)
            total+=ctrl.flags[live].sum(0)
            if trace is not None:trace(t,x,u,original,tape,live,ctrl.flags)
            estimate=physics(x.state,u,sim.lib)
            prev=step(sim,x,u)
            if sim.meta[:,1].all():break
        fly.info=total[-3:].tolist()
        fly.pace=dict(zip(FIELDS,total[:-3].tolist(),strict=True))
        return sim.meta.copy()
    return fly

def make(entry,seed):
    if 'pulse' in entry:
        assert list(entry)==['pulse']
        return pilot(Option(**entry['pulse']),seed)
    return prior(entry,seed)
