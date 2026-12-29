"""A diagonal learned gain between the recurrent and numerical estimates."""
import torch
from torch import nn
from crossgate.observer import describe, scale

def motion(g,n):
    a=scale(describe(g,n))
    p=g[:,5:7]
    v=g[:,3:5]/g[:,7:8].clamp_min(.1)
    # In a single-frequency ellipse aligned with the gate plane these
    # coefficients are orthogonal up to the two amplitude scales.
    cross=p[:,0]*p[:,1]+v[:,0]*v[:,1]
    return torch.cat((a,40.*cross[:,None]),1)

def features(prior,fitted,history,evidence):
    dt,d,pos,ok=history
    valid=ok & (d[:,:,0]>.25) & (d[:,:,0]<13.) & (dt>=-3.5)
    n=ok.sum(1)
    used=valid.sum(1)
    dist=d[:,:,0].clamp_min(.25)
    # Max excursion of the observed bearing from the most recent ray.
    bearing=d[:,:,1:]/dist[:,:,None]
    bend=(bearing-bearing[:,:1]).square().sum(2).sqrt()
    t=(-dt*valid).amax(1)
    x=((pos[:,0:1,0]-pos[:,:,0])*valid).amax(1)
    m=(bend*valid).amax(1)
    dd=((dist-dist[:,:1])*valid).amax(1)
    view=torch.stack([.5*t,x*.2,m*4.,dd*.2,dist[:,0]*.2,
                      used.float()/(1.+n),n.float().clamp_min(1.).log()-2.,(used==0).float()],1)
    a=evidence[:,:4].log1p()
    delta=evidence[:,4:]
    z=torch.cat((a,delta,delta.abs(),view.to(prior),
                 motion(prior,n),motion(fitted,n)),1)
    return z.clamp(-6.,6.)

class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(42,48),nn.SiLU(),nn.Linear(48,32),
                                nn.SiLU(),nn.Linear(32,5))
        self.register_buffer('assignment',torch.tensor([0,1,1,2,2,3,3,4]))
        nn.init.zeros_(self.core[-1].weight)
        nn.init.constant_(self.core[-1].bias,-1.)
    def forward(self,prior,proposal,inputs):
        alpha=self.core(inputs).sigmoid()
        return prior+(proposal-prior)*alpha[:,self.assignment]
