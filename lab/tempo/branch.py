"""Supply signed advantage labels. Only the training simulator is forked."""
from copy import copy
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
import torch
from feedback import hits
from pilot import physics,C
from branches.train_data import reset_state,step,measure
from branches.student import innovation
from refit.recovery import act
from .command import SIZE,WIDTH,SPAN,EVERY,pulse,features

def replica(world):
    """The parameters are frozen. Clone all mutable history across a fork."""
    other=copy(world)
    other.filter=copy(world.filter)
    for key in ('count','raw','geometry'):
        t=getattr(world.filter,key)
        if t is not None:setattr(other.filter,key,t.clone())
    other.buffer=world.buffer.clone() if world.buffer is not None else None
    other.last=None
    return other

@dataclass
class Final:
    state:np.ndarray
    meta:np.ndarray
    crossings:np.ndarray
    def outcome(self,t):
        h=self.crossings
        m=self.meta
        dead=m[:,1]>=2
        dt=.1*(t+SPAN)
        # Interpolate crossing times for the clearance cost. Finish time
        # remains on the same 5 ms clock as the race evaluator.
        event=(h[:,:,0]>.1*t+1.e-8)&(h[:,:,0]<=dt+1.e-8)
        weight=np.clip((dt-h[:,:,0])/.4,0.,1.)*event
        shortfall=np.clip(.40-h[:,:,4],0.,.80)
        cost=(3.*weight*shortfall**2).sum(1)
        x=self.state[:,0]
        v=self.state[:,7]
        spent=np.rint(m[:,3].astype(float)*200.)*.005
        exit_value=(m[:,1]==1)*np.maximum(0.,dt-spent)+(m[:,1]==0)*.12*(v-4.)/4.
        value=x*.25+exit_value-2.*dead-cost
        worst=np.where(event,h[:,:,4],1.).min(1)
        return np.stack([value,cost,dead,x,v,worst],1)
    def identical(self,second,keep):
        for key in vars(self):
            x=getattr(self,key)[keep]
            y=getattr(second,key)[keep]
            assert np.array_equal(x,y),(key,float(np.abs(x-y).max()))

def endpoint(sim):
    return Final(sim.dump()[:,:17].double().numpy(),sim.meta.copy(),hits(sim))

class Pair(NamedTuple):
    obs:torch.Tensor
    plus:torch.Tensor
    time:torch.Tensor
    lane:torch.Tensor
    target:torch.Tensor
    move:torch.Tensor

def join(batch):
    return Pair(*(torch.cat(x) for x in zip(*batch,strict=True)))

def other_path(sim,world,net,x,action,bias,t,rule,amount):
    alternate=replica(world)
    extra=0
    travel=x.previous.new_zeros(len(amount))
    for j in range(SPAN):
        if j:
            x=measure(sim,alternate,prev)
            bias=innovation(bias,x.state,estimate)
            action=act(sim.lib,alternate,net,x,bias,rule)[0]
        live=sim.meta[:,1]==0
        extra+=int(live.sum())
        changed=pulse(sim.lib,net,x,action,amount) if j<WIDTH else action
        travel+=(changed[:,0]-action[:,0])*torch.from_numpy(live)
        estimate=physics(x.state,changed,sim.lib)
        prev=step(sim,x,changed)
        if sim.meta[:,1].all():break
    return endpoint(sim),extra,travel

@torch.no_grad()
def collect(sim,init,net,b,speed,gap,rule,rng,offset,power=SIZE,check=False):
    assert 0<=offset<EVERY
    sim.lib.set_gate_speed(C.c_double(speed))
    prev=reset_state(sim,b,gap)
    world=init()
    bias=prev.previous.clone()
    estimate=None
    rows=[]
    held={}
    extra=steps=forks=0
    for t in range(200):
        x=measure(sim,world,prev)
        bias=innovation(bias,x.state,estimate)
        action,tape,*_=act(sim.lib,world,net,x,bias,rule)
        live=sim.meta[:,1]==0
        eligible=live&(x.passed.numpy()<6)
        steps+=int(live.sum())
        if t%EVERY==offset and t+SPAN<=200 and eligible.any():
            z=features(x,tape,action,bias)
            positive=torch.from_numpy(rng.integers(2,size=sim.n))
            change=(2.*positive.float()-1.)*power*torch.from_numpy(eligible)
            sim.save()
            try:
                alt,count,move=other_path(sim,world,net,x,action,bias,t,rule,change)
            finally:sim.restore()
            extra+=count
            forks+=1
            if check:assert torch.equal(sim.dump()[:,:17],x.state)
            held[t+SPAN]=(t,z,eligible,positive,alt,move)
        estimate=physics(x.state,action,sim.lib)
        prev=step(sim,x,action)
        done=sim.meta[:,1].all()
        for end in sorted(list(held)):
            if not done and end!=t+1:continue
            begin,z,keep,p,alt,move=held.pop(end)
            base=endpoint(sim)
            if power==0.:base.identical(alt,keep)
            delta=alt.outcome(begin)-base.outcome(begin)
            target=torch.from_numpy(delta[keep]).float()
            lane=torch.from_numpy(np.flatnonzero(keep))
            rows.append(Pair(z[keep],p[keep],torch.full_like(lane,begin),lane,target,move[keep]))
        if done:break
    assert not held and rows and (sim.meta[:,1]>0).all()
    result=join(rows)
    assert all(torch.isfinite(x).all() for x in result)
    return result,endpoint(sim),dict(original=steps,forks=forks,extra=extra,pairs=len(result.obs))
