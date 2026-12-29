"""Optional time objective on the last one or two gates.

This extension never changes the frozen preview implementation or its
settings. Its extra computation starts when the finish comes into view.
"""
from dataclasses import replace
import numpy as np
import torch
from pilot import physics,C
from branches.train_data import reset_state,measure,step
from branches.lookahead import rollout,adjust
from branches.student import innovation
from governor import reserve
from spacing import geometry
from .arrival import sensitivity,update
from .observer import advance

def project(lib,net,x,a,cfg):
    limited=net.output(x,a)
    return reserve(x,limited,lib,threshold=cfg.check) if cfg.check else limited

def check_path(lib,net,x,bias,gates,moves,cfg,last,cutoff):
    # Run the same motor-lag dynamics again with the candidate controls.
    # Recompute changes of crossing step from scratch. Use only predicted
    # locations. Include a signed time gain and a predicted clearance test.
    rows=torch.arange(len(x))
    end=cutoff.max().item()+1
    first=project(lib,net,x,moves[:,0],cfg)
    positions=[x[:,:3]]
    valid=torch.ones(len(x),dtype=torch.bool)
    attitudes=[]
    for j in range(end):
        a=first if j==0 else net.output(x,moves[:,j])
        x=physics(x,a,lib)
        x[:,:3]+=.05*cfg.innovation*bias
        x[:,7:10]+=cfg.innovation*bias
        bias=bias*.82
        positions.append(x[:,:3])
        attitudes.append(x[:,4:6].square().sum(1))
    p=torch.stack(positions,1)
    tilt=torch.stack(attitudes,1)
    # Tensors indexed by lane, forecast gate and time.
    dist=gates[:,:,0:1]-p[:,None,:,0]
    hit=(dist[:,:,1:]<=0)&(dist[:,:,:-1]>0)
    required=torch.arange(2)[None,:]<=last[:,None]
    valid&=((~required)|hit.any(-1)).all(1)
    index=hit.to(torch.int32).argmax(-1)
    before=p[rows[:,None],index]
    after=p[rows[:,None],index+1]
    frac=(gates[:,:,0]-before[:,:,0])/(after[:,:,0]-before[:,:,0]).clamp_min(.01)
    frac=frac.clamp(0.,1.)
    time=.1*(index+frac)
    center=advance(gates[:,:,:8],time[:,:,None])[:,:,1:3]
    vehicle=torch.lerp(before[:,:,1:],after[:,:,1:],frac[:,:,None])
    err=(center-vehicle).norm(dim=-1)*required
    attend=torch.arange(end)[None,:]<=index[rows,last,None]
    safe=(tilt<.28)&(p[:,1:,1].abs()<4.)&(p[:,1:,2]>.26)&(p[:,1:,2]<4.)
    valid&=(safe|~attend).all(1)
    return first,time[rows,last],err,valid

def sprint(lib,net,x,bias,cfg,tape,original,weight):
    k=x.passed
    last=(7-k).clamp(0,1)
    row=torch.arange(len(k))
    time=tape.t[row,last]
    small=tape.err.norm(dim=-1)+.55*tape.spread
    pressure=torch.where(tape.t>0,small,0.).amax(1)
    avail=((.51-pressure)/.22).clamp(0.,1.)
    ready=(k>=6)&(k<=7)&(time>.16)&(avail>0.)
    chosen=torch.zeros_like(ready)
    ids,=torch.where(ready)
    if not len(ids):return original,ready,chosen
    i=torch.arange(len(ids))
    slot=last[ids]
    knots=tape.interval[ids]
    end=knots[i,slot]
    state=tape.states[ids]
    u=tape.u[ids]
    a=state[i,end]
    b=physics(a,u[i,end],lib)
    dx=b[:,0]-a[:,0]+.05*cfg.innovation*bias[ids,0]*.82**end
    # A very slow, ill-conditioned crossing is left to the old controller.
    if (dx<=.15).any():
        accepted=dx>.15
        ready[ids[~accepted]]=False
        ids,slot,knots,end,state,u,dx=[v[accepted] for v in (ids,slot,knots,end,state,u,dx)]
        if not len(ids):return original,ready,chosen
    Jac=sensitivity(lib,state,u,tape.t[ids],knots,tape.slope[ids],slot,dx)
    moves=update(Jac,u,tape.err[ids],weight*avail[ids].double().numpy())
    g=x.gates
    if cfg.depth:g=geometry(g,x.history,k,x.state,x.all_counts,blend=1.)
    cmd,earlier,err,ok=check_path(lib,net,x.state[ids],bias[ids],g[ids],moves,cfg,slot,end)
    ok&=earlier+1.e-4<time[ids]
    # Bound miss and uncertainty separately in the predicted path. Neither
    # the error quantile nor the attitude margin is a safety guarantee.
    err_bound=err+.70*tape.spread[ids]*(tape.t[ids]>0)
    ok&=(err_bound.amax(1)<.50)&(err.amax(1)<.25)
    chosen[ids]=ok
    result=original.clone()
    result[ids[ok]]=cmd[ok]
    return result,ready,chosen

@torch.no_grad()
def action(lib,w,net,x,bias,cfg,weight,pace):
    tail=weight>0. and bool((x.passed>=6).any())
    # Preserve forward states for the adjoint, without changing what
    # gets linearized in the earlier controller.
    store=replace(cfg,linearize=1.e10) if tail and cfg.linearize<0. else cfg
    tape=rollout(lib,w,net,x,bias,store)
    plan=cfg
    if pace!='normal':
        from .pace import faster
        plan=faster(cfg,tape,x.passed,pace)
    request,_=adjust(tape,x.state,x.passed,plan,lib)
    a=project(lib,net,x.state,request,cfg)
    ready=chosen=torch.zeros(len(a),dtype=torch.bool)
    if tail:
        a,ready,chosen=sprint(lib,net,x,bias,cfg,tape,a,weight)
    return a,ready,chosen

@torch.no_grad()
def race(sim,w,net,base,speed,gap,cfg,weight=0.,collect=None,*,pace='normal'):
    """Apply optional pacing before gate six and time targeting afterwards."""
    sim.lib.set_gate_speed(C.c_double(speed))
    state=reset_state(sim,base,gap)
    bias=state.previous.clone()
    prediction=None
    stats=[0,0]
    for t in range(200):
        x=measure(sim,w,state)
        live=sim.meta[:,1]==0
        bias=innovation(bias,x.state,prediction)
        a,ready,chosen=action(sim.lib,w,net,x,bias,cfg,weight,pace)
        if weight:
            stats[0]+=int(ready[live].sum())
            stats[1]+=int(chosen[live].sum())
        if collect is not None:collect(t,x,a,chosen)
        prediction=physics(x.state,a,sim.lib)
        state=step(sim,x,a)
        if sim.meta[:,1].all():break
    return sim.meta.copy(),stats
