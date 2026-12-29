"""Small receding horizon correction in front of a fixed residual pilot.

Each preview starts after the *current* camera update. It rolls out the same
policy with no new measurements, so gate estimates age and the most recent
innovation decays. The four-dimensional box solve is an approximation. No
guarantee on future feasibility and no access to true gate geometry.
"""
from dataclasses import dataclass
import numpy as np
import torch
from confidence_model import at_horizon
from governor import reserve
from spacing import geometry
from refine import step_response
from pilot import C,physics,N
from bounded.box import solve
from .train_data import reset_state,measure,step
from .student import innovation

@dataclass(frozen=True)
class Preview:
    horizon:int=14
    # Ignore the inner radius of each crossing residual in metres.
    radius:float=.10
    # Shrink this tolerance when an older measurement makes a tight fit risky.
    uncertain:float=.25
    gamma:float=.95
    damping:float=.055
    forward:float=.66
    second:float=.48
    innovation:float=.85
    brake:float=.36
    speed:float=0.
    boost:float=0.
    check:float=.395
    depth:bool=True
    # For large errors, replace fixed-lag sensitivities with the local
    # transition Jacobian. A negative value skips this extra computation.
    linearize:float=-1.
    authority:str=""
    lens:bool=False

@dataclass
class Tape:
    u:torch.Tensor
    t:torch.Tensor
    err:torch.Tensor
    slope:torch.Tensor
    spread:torch.Tensor
    seen:torch.Tensor
    age:torch.Tensor
    interval:torch.Tensor
    states:torch.Tensor|None

def mixed_policy(net,s,g,n,k,u,bias,quant):
    base,z=net.embed(s,g,n,k,u,bias,quant=quant)
    return net.predict(base,z,s)

@torch.no_grad()
def rollout(lib,w,net,x,bias,cfg):
    s,g,n,k,u=x.state,x.gates,x.count,x.passed,x.previous
    # Use numeric depth support only for the preview. The first requested
    # action is always the unmodified one-pass student's exact action.
    quant=net.uncertainty_state(g,n)
    initial=mixed_policy(net,s,g,n,k,u,bias,quant)
    if cfg.depth:g=geometry(g,x.history,k,s,x.all_counts,blend=1.)
    z=quant.view(len(s),2,*quant.shape[1:])
    hold=z
    rows=torch.arange(len(s))
    which=torch.zeros_like(k)
    t=s.new_zeros(len(s),2)
    err=s.new_zeros(len(s),2,2)
    slope=err.clone()
    if cfg.lens:
        offset=torch.zeros_like(err)
        rate=torch.zeros_like(err)
    actions=[]
    states=[]
    intervals=torch.full((len(s),2),-1,dtype=torch.long)
    for j in range(cfg.horizon):
        a=initial if j==0 else mixed_policy(net,s,g,n,k,u,bias,hold.flatten(0,1))
        actions.append(a)
        if cfg.linearize>=0:states.append(s)
        y=physics(s,a,lib)
        y[:,:3]+=.05*cfg.innovation*bias
        y[:,7:10]+=cfg.innovation*bias
        gp=w.step(g)
        old=g[:,0,:3]-s[:,:3]
        new=gp[:,0,:3]-y[:,:3]
        hit=(old[:,0]>0)&(new[:,0]<=0)&(g[:,0,-2]>.5)
        if hit.any():
            i=rows[hit]
            plane=which[hit]
            intervals[i,plane]=j
            dx=(old[i,0]-new[i,0]).clamp_min(.01)
            f=(old[i,0]/dx).clamp(0.,1.)
            move=new[i,1:]-old[i,1:]
            t[i,plane]=(j+f)*.1
            err[i,plane]=old[i,1:]+f[:,None]*move
            slope[i,plane]=move/dx[:,None].clamp_min(.15)
            if cfg.lens:
                start=g[i,0,5:7]
                arc=gp[i,0,5:7]-start
                offset[i,plane]=start+f[:,None]*arc
                rate[i,plane]=arc/dx[:,None].clamp_min(.15)
            which[i]+=1
            gp[i,0]=gp[i,1]
            gp[i,1]=0.
            n=n.clone()
            n[i,0]=n[i,1]
            n[i,1]=0
            k=k+hit.long()
            hold=hold.clone()
            hold[i,0]=hold[i,1]
            hold[i,1]=0.
        s,g,u,bias=y,gp,a,bias*.82
    look=x.gates[:,:,-1]+t
    spread=at_horizon(quant,look.flatten(),1,1).view_as(t)
    if cfg.lens:
        from .lens import adjust as recenter
        tail=at_horizon(quant,look.flatten(),1,2).view_as(t)
        err,slope=recenter(err,slope,offset,rate,tail,t>0)
    return Tape(torch.stack(actions,1),t,err,slope,spread,x.gates[:,:,-2],x.gates[:,:,-1],intervals,
                torch.stack(states,1) if states else None)

def adjust(tape,s,k,cfg,lib=None):
    # Derive the gate-plane displacement matrix once per preview, with a
    # first-order attitude delay for lateral and forward commands. The
    # change in arrival time displaces both the gate and the drone.
    u=tape.u
    m,H,_=u.shape
    times=tape.t.numpy()
    e=tape.err.numpy()
    slope=tape.slope.numpy()
    length=np.linalg.norm(e,axis=2)
    dead=np.maximum(0.,cfg.radius-cfg.uncertain*tape.spread.numpy())
    scale=np.maximum(length-dead,0.)/np.maximum(length,1.e-7)
    err=(scale[...,None]*e).reshape(m,4)
    rem=times[:,:,None,None]-.1*np.arange(H+1)[None,None,:,None]
    resp=step_response(rem,np.array([.115,.024]),.18)[0]
    G=6.*(resp[:,:,:-1]-resp[:,:,1:])
    a=np.zeros((m,2,2,H,3))
    a[:,:,0,:,1]=G[...,0]
    a[:,:,1,:,2]=G[...,1]
    a[:,:,:,:,0]=cfg.forward*slope[:,:,:,None]*G[:,:,None,:,0]
    a=a.reshape(m,4,-1)
    if cfg.linearize>=0:
        from .tangent import replace_matrix
        indicator=np.where(times>0,length,0.).max(1)
        which=indicator>=cfg.linearize
        a=replace_matrix(a,lib,tape,which,cfg.forward)
    diag=np.broadcast_to(np.array([1.,1.,1./cfg.second,1./cfg.second])*cfg.damping,(m,4)).copy()
    # Favor extra progress when both the crossing margin and speed permit.
    # All braking comes from predicted misses. A level flight with the same
    # estimated error in an outage receives the same rule at the next tick.
    see=tape.seen.numpy()
    risk=np.clip((length+.40*tape.spread.numpy()-.29)/.20,0.,1.)*np.clip((times-.20)/.35,0.,1.)
    weight=np.max(risk,axis=1)
    if cfg.authority:
        from .reach import pressure
        assert cfg.authority in ('common','separate')
        hard=pressure(G,e,times,u.numpy(),cfg.authority=='common')
        # Let a turn with little remaining authority deviate farther from
        # the proposed policy, without changing the hard command limits.
        diag*=1.-.48*hard[:,None]
        weight=np.maximum(weight,hard)
    v=s[:,7].numpy()
    ease=np.clip((v-2.45)*.8,0.,1.)
    fresh=np.clip(1.-np.maximum(tape.age[:,0].numpy()-.10,0.),0.,1.)*see[:,0]
    pace=np.clip((cfg.speed-v)*.8,0.,1.)
    allow=(1.-weight)*fresh*(.55+.45*np.maximum(see[:,1],(k.numpy()>=7)))
    ref=np.zeros((m,3*H))
    drive=cfg.boost*allow*pace-cfg.brake*weight*ease
    ref[:,::3]=drive[:,None]*np.exp(-.54*np.arange(H))
    multiplier=np.ones_like(ref)
    multiplier[:,::3]=cfg.forward
    nominal=u.reshape(m,-1).double().numpy()
    bounds=multiplier*cfg.gamma
    lo=np.maximum(-.38,(-1.-nominal)/bounds)
    hi=np.minimum(.38,(1.-nominal)/bounds)
    d=solve(a,err,diag,ref,lo,hi)
    correction=(d*bounds).reshape(m,H,3)
    return u[:,0]+torch.tensor(correction[:,0],dtype=u.dtype),correction

@torch.no_grad()
def act(lib,w,net,x,bias,cfg):
    tape=rollout(lib,w,net,x,bias,cfg)
    request,change=adjust(tape,x.state,x.passed,cfg,lib)
    a=net.output(x.state,request)
    if cfg.check:a=reserve(x.state,a,lib,threshold=cfg.check)
    return a,tape,change

@torch.no_grad()
def race(sim,w,net,b,v,gap,cfg,collect=None):
    sim.lib.set_gate_speed(C.c_double(v))
    state=reset_state(sim,b,gap)
    bias=state.previous.clone()
    prediction=None
    for t in range(200):
        x=measure(sim,w,state)
        bias=innovation(bias,x.state,prediction)
        a,tape,change=act(sim.lib,w,net,x,bias,cfg)
        if collect is not None:collect(t,x,a,bias,tape,change)
        prediction=physics(x.state,a,sim.lib)
        state=step(sim,x,a)
        if sim.meta[:,1].all():break
    return sim.meta.copy()
