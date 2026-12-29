"""Closed loop using the same observer, commands and 200 Hz vehicle.

The preview is the numerical rollout from feedback.py with a control tape
added. The unsaturated path is retained for an exact regression test.
"""
from dataclasses import dataclass,replace
from functools import partial
import numpy as np
import torch
from feedback import N,step_response,request,project,correct
from pilot import reset,physics,pair,observe_world
from arrival import Arrival,choice
from governor import reserve
from spacing import geometry
from .box import solve

@dataclass(frozen=True)
class Setting:
    horizon:int=14
    bounded:bool=True
    speed:float=1.
    extra:float=0.
    boost:float=0.

def preview(world,net,lib,s,g,u,p,bias,steps=14):
    n=len(s)
    v=p.unbind(-1)
    which=torch.zeros(n,dtype=torch.long)
    rows=torch.arange(n)
    time=s.new_zeros(n,2);error=s.new_zeros(n,2,2);slope=s.new_zeros(n,2,2)
    tape=[]
    for j in range(steps):
        a=request(net,s,g,u,v)
        tape.append(a)
        y=physics(s,a,lib)
        # A leaky estimate of the last velocity innovation (m/s over 0.1 s).
        du=bias*v[11][:,None]*np.exp(-.19*j)
        y[:,:3]+=du*.05
        y[:,7:10]+=du
        gp=world.step(g)
        old=g[:,0,:3]-s[:,:3]
        new=gp[:,0,:3]-y[:,:3]
        cross=(old[:,0]>0)&(new[:,0]<=0)&(g[:,0,-2]>.5)
        if cross.any():
            i=rows[cross]; k=which[cross]
            dx=(old[i,0]-new[i,0]).clamp_min(.01)
            frac=(old[i,0]/dx).clamp(0,1)
            delta=new[i,1:]-old[i,1:]
            time[i,k]=(j+frac)*.1
            error[i,k]=old[i,1:]+frac[:,None]*delta
            slope[i,k]=delta/dx[:,None].clamp_min(.15)
            which[i]+=1
            gp[i,0]=gp[i,1]
            gp[i,1]=0.
        s,g,u=y,gp,a
    return torch.stack(tape,1),time.numpy(),error.numpy(),slope.numpy()

def constrained(tape,times,error,slope,p,prefer,*,solver=True):
    n,steps,_=tape.shape
    cap,share,_,_,_,_,_,gain,ld,forward,second,_,_,_,_,_=p.unbind(-1)
    rem=times[:,:,None,None]-.1*np.arange(steps+1)[None,None,:,None]
    response=step_response(rem,np.array([.115,.024]),.18)[0]
    M=6.*(response[:,:,:-1]-response[:,:,1:])
    A=np.zeros((n,2,2,steps,3))
    A[:,:,0,:,1]=M[:,:,:,0]
    A[:,:,1,:,2]=M[:,:,:,1]
    A[:,:,:,:,0]=forward.numpy()[:,None,None,None]*slope[:,:,:,None]*M[:,:,None,:,0]
    A=A.reshape(n,4,-1)

    # Same four residuals, positive diagonal inverse weight and progress
    # reference. Saturation is relative to each successive nominal command.
    if not solver:
        return correct(tape[:,0],times,error,slope,p,steps=steps,prefer=prefer)
    diag=np.broadcast_to(np.exp(ld.numpy())[:,None],(n,4)).copy().astype(float)
    diag[:,2:]/=second.numpy()[:,None]
    ref=np.zeros((n,steps*3))
    if prefer is not None:ref[:,::3]=prefer[:,None]*np.exp(-.54*np.arange(steps))[None,:]
    multiplier=np.ones_like(ref)
    multiplier[:,::3]=np.maximum(forward.numpy()[:,None],1.e-6)
    # Correction in normalized input space, before the common tilt projection.
    # Guarantee each raw component stays within the unit command box after
    # applying the learned gain. The old 0.35 bound is before that gain.
    nominal=tape.numpy().reshape(n,-1).astype(float)
    lower=np.maximum(-.35,(-1.-nominal)/gain.numpy()[:,None])/multiplier
    upper=np.minimum(.35,(1.-nominal)/gain.numpy()[:,None])/multiplier
    d=solve(A,error.reshape(n,4),diag,ref,lower,upper)
    shift=d[:,:3].copy()
    shift[:,0]*=forward.numpy()
    a=tape[:,0]+gain[:,None]*torch.from_numpy(shift.astype('f'))
    return project(a,cap,share)

class Controller:
    def __init__(self,world,actor,params,setting=Setting(),opts=None):
        self.world=world
        self.actor=actor
        self.params=params
        self.setting=setting
        s=opts or choice()
        self.goal=Arrival(world.controller_seed,replace(s,
            progress=s.progress*setting.speed,
            terminal=s.terminal*setting.speed,
            slack=s.slack+setting.extra))
        self.geometry=partial(geometry,blend=1.)
        self.gain=setting.boost

    @torch.no_grad()
    def action(self,lib,s,g,u,k,bias,counts):
        q=self.goal
        p=q.pace(s,g,k,self.params)
        if self.gain:
            p=p.clone()
            p[:,4]+=self.gain
        tape,t,e,slope=preview(self.world,self.actor,lib,s,g,u,p,bias,self.setting.horizon)
        prefer=q.preferred(s,k,t,e)
        a=constrained(tape,t,e,slope,p,prefer,solver=self.setting.bounded)
        a=q.limit_turn(s,a,t,e,g)
        a=q(s,g,a,k,counts)
        return reserve(s,a,lib,threshold=.395)

    @torch.no_grad()
    def race(self,sim,base,first,span,observer=None):
        # Only the simulator gets course ID, camera schedule and dropout.
        h,k,u=reset(sim,base,.12,first,span)
        live=torch.ones(N,dtype=torch.bool)
        bias=torch.zeros(N,3)
        counts=torch.zeros(N,10,dtype=torch.long)
        pred=None
        for t in range(201):
            x=sim.dump()
            h=observe_world(self.world,h,x)
            s=x[:,:17]
            counts[:,:8]+=x[:,22::6].long()
            g=self.goal.aim(pair(h,k),h,k,s,counts,base=self.geometry)
            if pred is not None:bias=.35*bias+.65*(s[:,7:10]-pred[:,7:10]).clamp(-.18,.18)
            if not live.any() or t==200:break
            u=self.action(sim.lib,s,g,u,k,bias,counts)
            if observer is not None:observer(t,s,g,k,live,u)
            pred=physics(s,u,sim.lib)
            sim.advance(u,False)
            k=torch.tensor(sim.meta[:,2]).long()
            live=torch.tensor(sim.meta[:,1]==0)
        return sim.meta.copy()
