"""A one-pass residual actor with a closed-form moving-gate input.

The only physics call during execution predicts the result of the command
already sent. It gives a velocity innovation at the *next* measurement.
There is no action search at inference. The causal GRU, error decoder and
original imitation student are frozen.
"""
from pathlib import Path
import torch
from torch import nn
from pilot import cat,physics,feature,load_actor
from confidence_model import load,features,at_horizon
from .authority import limit,Limit
from .train_data import measure,step,reset_state

# 24 vehicle features and 25 descriptors for each of two moving gates.
D=24+2*25
WIDTH=192

class Residual(nn.Module):
    def __init__(self,n=D):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,z):
        return .65*self.net(z).tanh()

def innovation(old,s,pred):
    if pred is None:return old
    return .35*old+.65*(s[:,7:10]-pred[:,7:10]).clamp(-.18,.18)

def gate_descriptor(s,g,n,quant,bias,normal_y):
    # A single time estimate to compute input features, with a launch
    # acceleration proxy. It is never optimized or compared across controls.
    vx=s[:,7:8].clamp_min(.3)
    dist=(g[:,:,0]-s[:,0:1]).clamp_min(0.)
    accel=.82*(4.5-vx).clamp(0.,4.)
    tau=(2.*dist/(vx+(vx.square()+2*accel*dist).sqrt())).clamp(.045,2.55)
    seen=g[:,:,-2]
    age=g[:,:,-1]
    h=(age+tau).reshape(-1)
    r90=at_horizon(quant,h,1,1).view_as(age)
    r975=at_horizon(quant,h,1,2).view_as(age)
    omega=g[:,:,7:8].clamp_min(.1)
    angle=omega*tau[:,:,None]
    c=g[:,:,5:7]
    vel=g[:,:,3:5]
    phase=c*angle.cos()+vel*angle.sin()/omega
    rate=vel*angle.cos()-c*omega*angle.sin()
    equilibrium=g[:,:,1:3]-c-s[:,None,1:3]
    raw=equilibrium+phase
    # Extra geometric channels allow the student to learn which estimated
    # crossing point to use in a gap and how much momentum to cancel.
    t=tau[:,:,None]
    pos=g[:,:,1:3]-s[:,None,1:3]
    v=s[:,None,8:10]
    settle=torch.stack((normal_y*.62,normal_y*0.),1)[:,None,:]
    coast=v*t+settle*(t-.10).clamp_min(0.)+.55*bias[:,None,1:]*t
    err=raw-coast
    need=err/(3.*t.square()+.085)
    scalars=torch.stack([dist/4.,tau,age,n.float().clamp_max(28)/14.,
                         g[:,:,7]/4.,r90*3.,r975*2.,(r975-r90)*5.],-1)
    data=cat(pos,raw,phase,rate*.5,equilibrium,err,need,
             (raw/(t+.12)-v)*.5,scalars)
    assert data.shape[2]==24
    return cat(data*seen[:,:,None],seen[:,:,None]).flatten(1)

def encode(s,g,n,k,u,bias,a,quant):
    w,x,y,z=s[:,3:7].unbind(1)
    tx=2*(x*z+w*y)
    ty=2*(y*z-w*x)
    ego=cat(s[:,7:10]*.4,s[:,4:7]*3.,s[:,10:13]/6.,
            (s[:,13:17]-.25)*7.,u,bias*10.,a,
            torch.stack((tx,ty),1)*1.5)
    assert ego.shape[1]==24
    gates=gate_descriptor(s,g,n,quant,bias,ty)
    features=cat(ego,gates).clamp(-4.,4.)
    assert features.shape[1]==D
    return features

class Student(nn.Module):
    def __init__(self,seed,parent='imitate'):
        super().__init__()
        self.base=load_actor(f'distilled/{parent}-{seed}/actor.pt').requires_grad_(False)
        self.uncertainty=load(seed+100)
        self.residual=Residual()
        self.seed=seed
        self.limit=Limit()

    @torch.no_grad()
    def uncertainty_state(self,g,n):
        return self.uncertainty(features(g[:,:,8:328].reshape(-1,320),n))

    def embed(self,s,g,n,k,u,bias,original=None,quant=None):
        if original is None:original=feature(g,s,u)
        a=self.base(original).clamp(-1.,1.)
        z=encode(s,g,n,k,u,bias,a,self.uncertainty_state(g,n) if quant is None else quant)
        return a,z

    def output(self,s,u):
        return limit(s,u.clamp(-1.,1.),self.limit)

    def predict(self,a,z,s):
        return self.output(s,a+self.residual(z))

    def sample(self,x,bias):
        ref,z=self.embed(x.state,x.gates,x.count,x.passed,x.previous,bias,x.feature)
        return self.predict(ref,z,x.state),ref,z

    @torch.no_grad()
    def race(self,sim,w,base,v,gap,collect=None):
        from pilot import C
        sim.lib.set_gate_speed(C.c_double(v))
        h=reset_state(sim,base,gap)
        bias=h.previous.clone()
        pred=None
        for j in range(200):
            x=measure(sim,w,h)
            bias=innovation(bias,x.state,pred)
            a,ref,z=self.sample(x,bias)
            if collect is not None:collect(j,x,a,ref,z,bias)
            pred=physics(x.state,a,sim.lib)
            h=step(sim,x,a)
            if sim.meta[:,1].all():break
        return sim.meta.copy()
