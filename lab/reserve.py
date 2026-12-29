"""Ablation for a gate that has never been observed.

Backup policy acts on the same kinematic inputs as the regular policy.
No dropout, gate motion, hidden pose, or time-to-recovery signal.
"""
import torch
from dataclasses import dataclass
from arrival import Arrival
from feedback import project

@dataclass(frozen=True)
class Config:
    brake:float=.52
    cap:float=.86
    center:float=.65
    damping:float=.7
    speed:float=0.
    radius:float=0.
    age:float=1.6

class Recovery(Arrival):
    def __init__(self,seed,cfg,params=Config()):
        super().__init__(seed,cfg)
        self.rules=params
        self.record=[]
        self.holding=None
    @torch.no_grad()
    def __call__(self,s,g,a,k,counts):
        n,age,_,radius=self.transition
        normal=super().__call__(s,g,a,k,counts)
        ctrl=self.rules
        valid=(k>0)&(k<8)
        unknown=n[:,0]==0
        if self.holding is None:self.holding=k.new_full(k.shape,-1)
        active=unknown.clone()
        if ctrl.radius:
            # A stale forecast can be as uncertain as the narrowest opening.
            # Require room for deceleration before committing to a near-stop.
            v=s[:,7].clamp_min(0.)
            room=g[:,0,0]-s[:,0]>.8+.16*v+v.square()/9.
            stale=(age[:,0]>=ctrl.age)&(radius[:,0]>=ctrl.radius)
            active|=(room&stale)|((self.holding==k)&(age[:,0]>.01))
        active&=valid
        self.holding=torch.where(active,k,-1)
        self.record.append(active)
        if not ctrl.brake or not active.any():return normal
        x=s[active]
        # When the gate has never been seen, use the training distribution's
        # mean opening. A weak track supplies the estimated equilibrium.
        target=g[active,0,1:3]-g[active,0,5:7]
        goal=torch.where(unknown[active,None],x.new_tensor([0.,2.1]),target)
        y=ctrl.center*(goal[:,0]-x[:,1])-ctrl.damping*x[:,8]
        z=ctrl.center*(goal[:,1]-x[:,2])-ctrl.damping*x[:,9]
        forward=ctrl.speed*torch.where(unknown[active],1.,
                    (g[active,0,0]-x[:,0]-1.9).clamp(0.,1.))
        fwd=ctrl.brake*(forward-x[:,7])
        action=torch.stack((fwd,y,z.clamp(-.68,.64)),1)
        cap=torch.full_like(fwd,ctrl.cap)
        normal[active]=project(action,cap,torch.zeros_like(fwd))
        return normal

def flight(sim,w,a,base,first,span,p,cfg,params=Config(),trace=None,**kw):
    from racer import control,geometry,partial
    q=Recovery(w.controller_seed,cfg,params)
    control(sim,w,a,base,.12,first,span,p,mode='refined',governor=q,
        geometry=partial(q.aim,base=partial(geometry,blend=1.)),
        pace=q.pace,objective=q.preferred,reserve_turn=q.limit_turn,**kw)
    if trace is not None:trace.extend(t.numpy() for t in q.record)
    return torch.stack(q.record).sum(0).numpy()
