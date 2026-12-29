"""No layout ID, forced outage timing or gate labels enter a policy."""
from typing import NamedTuple
import numpy as np
import torch
from .courses import starts
from pilot import N,pair,observe_world,feature,reset

class State(NamedTuple):
    tracks:torch.Tensor
    count:torch.Tensor
    index:torch.Tensor
    previous:torch.Tensor

class Measurement(NamedTuple):
    state:torch.Tensor
    gates:torch.Tensor
    count:torch.Tensor
    previous:torch.Tensor
    feature:torch.Tensor
    history:torch.Tensor
    all_counts:torch.Tensor
    passed:torch.Tensor

def reset_state(sim,base,gap):
    h,k,u=reset(sim,base,.12,starts(base),np.broadcast_to(gap,N).copy())
    sim.meta.fill(0.)
    return State(h,torch.zeros(N,10,dtype=torch.long),k,u)

@torch.no_grad()
def measure(sim,world,state):
    obs=sim.dump()
    h=observe_world(world,state.tracks,obs)
    n=state.count.clone()
    n[:,:8]+=obs[:,22::6].long()
    k=state.index
    s=obs[:,:17]
    g=pair(h,k)
    counts=n.gather(1,torch.stack((k,k+1),1))
    return Measurement(s,g,counts,state.previous,feature(g,s,state.previous),h,n,k)

@torch.no_grad()
def step(sim,record,u):
    u=u.contiguous()
    sim.advance(u,False)
    key=torch.tensor(sim.meta[:,2]).long()
    return State(record.history,record.all_counts,key,u)
