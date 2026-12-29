"""Combine a smooth gate loss and an action-conditioned empirical event cost."""
import torch
from torch import nn
import torch.nn.functional as F
from .student import D
from .smooth import segment
from pilot import physics,cat
from .paired import merge

class Slope(nn.Module):
    # Locally affine approximation of the cost at the unperturbed command.
    # The intercept cancels in each pair. Fit the slope against the actual
    # impulse after clipping. This is an approximation at finite pulse size.
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(D+3,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,3))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
    def forward(self,d):
        return self.mlp(cat(d.inputs,d.cmd))

def directional(cost,d):
    return (cost*d.delta).sum(1)

@torch.no_grad()
def error(critic,d):
    y=d.target
    z=directional(critic(d),d)
    k=y.abs()>.03
    # Fixed 0.1 s forward pulse, 6 m/s² per normalized command,
    # 0.75 s effective response after lag and feedback. This is an
    # intentionally simple competitor for a progress-aware critic.
    guess=-.38*.6*.75*d.delta[:,0]
    return dict(axial_sign=int(((y*guess>0)&k).sum()),held_sse=float((y-z).square().sum()),held_zero=float(y.square().sum()),axial_sse=float((y-guess).square().sum()),
        held_n=int(k.sum()),held_sign=int(((y*z>0)&k).sum()))

def fit(critic,optimizer,data,steps):
    critic.requires_grad_(True)
    total=0.
    for _ in range(steps):
        batch=data.select(torch.randint(len(data.target),(256,)))
        g=critic(batch)
        loss=(directional(g,batch)-batch.target).square().mean()+.025*g.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(),1.)
        optimizer.step()
        total+=loss.item()
    critic.requires_grad_(False)
    return total/steps

def moving(sim,w,student,d,first,horizon=7,drive=.34):
    # Short closed-loop rollout through explicit physics and causal gate
    # estimates. Only the estimates on hand at the branch point are used.
    s,g,n,k,bias=d.raw,d.gates,d.count,d.passed,d.bias
    prev=d.prev
    a=first
    total=0.
    for j in range(horizon):
        if j:
            x,z=student.embed(s,g,n,k,prev,bias)
            a=student.predict(x,z,s)
        y=physics(s,a,sim.lib)
        # Decay measured velocity innovation for the imagined transition.
        y=cat(y[:,:3]+.05*bias,y[:,3:7],y[:,7:10]+bias,y[:,10:])
        gp=w.step(g)
        cost,cross=segment(s,g,a,prev,y,gp,drive)
        total=total+(.98**j)*cost.mean()
        shift=torch.stack((gp[:,1],torch.zeros_like(gp[:,1])),1)
        g=torch.where(cross[:,None,None],shift,gp)
        n=torch.where(cross[:,None],torch.stack((n[:,1],torch.zeros_like(n[:,1])),1),n)
        k=k+cross.long()
        s,prev,bias=y,a,bias*.82
    return total/horizon

def flatten(loss,params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)])

def update(sim,w,net,actor_ref,critic,opt,observations,*,mode,lr=.000085,steps=6,batch_size=128,
           drive=.34,event_factor=1.,anchor=4.):
    assert mode in ('joint','path','event')
    weights=tuple(net.residual.parameters())
    opt.param_groups[0]['lr']=lr
    trace=[]
    for i in range(steps):
        d=observations.select(torch.randint(len(observations.target),(batch_size,)))
        residual=net.residual(d.inputs)
        first=net.output(d.raw,d.base+residual)
        g=critic(d).detach()
        paired=(g*(first-d.cmd)).sum(1).mean()
        dynamics=moving(sim,w,net,d,first,drive=drive)
        anchor_diff=residual-actor_ref(d.inputs).detach()
        stability=anchor*anchor_diff.square().sum(1).mean()
        if i==0:
            x,y=flatten(dynamics,weights),flatten(paired,weights)
            norms=(float(x.norm()),float(y.norm()))
            scale=float((x.norm()*event_factor/y.norm().clamp_min(.0001)).clamp(.25,18.))
            angle=float(F.cosine_similarity(x,y,dim=0))
        total=stability
        if mode!='event':total=total+dynamics
        if mode!='path':total=total+scale*paired
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm=nn.utils.clip_grad_norm_(weights,1.)
        assert torch.isfinite(norm)
        opt.step()
        trace.append(float(norm))
    with torch.no_grad():
        delta=net.residual(observations.inputs)-actor_ref(observations.inputs)
    return dict(path_norm=norms[0],event_norm=norms[1],cosine=angle,beta=scale,
                rms=float(delta.square().mean().sqrt()),mean_grad=sum(trace)/len(trace))
