"""Use a causal estimate of gate prediction error to set the approach speed."""
from dataclasses import dataclass,asdict
import numpy as np
import torch
from confidence_model import load,features,at_horizon
from governor import Caution
from pathlib import Path
import json

@dataclass(frozen=True)
class Settings:
    # mix=0 uses only the old sighting-count table.
    mix: float=1.
    onset: float=.30
    gain: float=.52
    second: float=.72
    tail: float=0.
    cost: float=0.
    kind: int=1
    age: float=.25
    floor: float=2.60
    horizon: float=2.45
    contraction: float=0.
    anchor_from: float=.17
    anchor_width: float=.28
    anchor_age: float=.30
    anchor_ramp: float=.55
    lateral: float=0.
    miss: float=.30
    saturation: float=.70
    climb: bool=True
    cruise: float=0.
    onset_cruise: float=.36
    final: float=0.
    straight: float=0.
    progress: float=0.
    terminal: float=0.
    slack: float=.38
    caution: float=.70

def choice(actor='refined'):
    selected=json.loads(Path('chosen.json').read_text())
    record=selected if actor=='refined' else selected['independent'][actor]
    return Settings(**record['settings'])

class Arrival:
    """No access to outage timing, gate parameters or future observations."""
    def __init__(self,seed,settings=None):
        self.cfg=settings or choice()
        self.table=Caution().table
        self.model=load(seed+100) if self.cfg.mix>0 else None
        self.logs=None

    @torch.no_grad()
    def forecast(self,s,g,k,counts):
        c=self.cfg
        x=s[:,0:1]
        vx=s[:,7:8]
        n=counts.gather(1,torch.stack((k,k+1),1))
        age=torch.where(n>0,g[:,:,-1],torch.ones_like(g[:,:,0]))
        depth=(g[:,:,0]-x).clamp_min(0.)
        eta=depth/vx.clamp_min(2.9)
        tau=age+eta
        estimate=self.table[(n-1).clamp(0,15),(10*tau).round().long().clamp(0,30)]
        if self.model is not None:
            latent=g[:,:,8:328].reshape(-1,320)
            quant=self.model(features(latent,n))
            rad90=at_horizon(quant,tau.flatten(),c.kind,1).view_as(estimate)
            rad975=at_horizon(quant,tau.flatten(),c.kind,2).view_as(estimate)
            novel=rad90+c.tail*(rad975-rad90)
            estimate=torch.lerp(estimate,novel,c.mix)
        return n,age,eta,estimate

    @torch.no_grad()
    def aim(self,g,h,k,s,counts,base=None):
        """Pull the planned crossing toward the estimated equilibrium.

        Uses a different target in the planner only. The actual filter state,
        estimated depth, phase velocity and future measurement updates are
        unchanged. The effect persists through the nominal crossing rollout.
        """
        z=base(g,h,k,s,counts) if base is not None else g
        c=self.cfg
        self.transition=self.forecast(s,z,k,counts)
        if not c.contraction:return z
        n,age,eta,error=self.transition
        uncertain=((error-c.anchor_from)/c.anchor_width).clamp(0.,1.)
        stale=((age-c.anchor_age)/c.anchor_ramp).clamp(0.,1.)
        amount=(c.contraction*stale*uncertain*(n>0)).unsqueeze(-1)
        # At every future h, p'(h) = b + (1 - amount)(p(h) - b).
        # Scale both c and v for an exactly consistent harmonic evolution.
        result=z.clone()
        result[:,:,1:3]-=z[:,:,5:7]*amount
        result[:,:,3:7]*=1.-amount
        return result

    def pace(self,s,g,k,p):
        """Relax the approach speed only where visibility supports it.

        After seven passes the race ends at the next crossing. No brake
        reserve is needed for another turn. Away from the finish, reward
        speed only when both upcoming gates are well observed and aligned.
        """
        c=self.cfg
        if c.final==0. and c.straight==0.:return p
        n,age,eta,error=self.transition
        trust=((.25-error)/.13).clamp(0.,1.)*((.30-age)/.20).clamp(0.,1.)*(n>0)
        # Limit incentives if already fast. No simulation labels are used.
        room=((5.55-s[:,7])/1.1).clamp(0.,1.)
        bend=(g[:,1,1:3]-g[:,0,1:3]).norm(dim=1)
        weight=torch.where(k==7,torch.full_like(room,c.final),
                  c.straight*trust[:,1]*((1.5-bend)/.8).clamp(0.,1.))
        out=p.clone()
        out[:,4]+=weight*trust[:,0]*room
        return out

    def preferred(self,s,k,t,e):
        """Prefer short bursts of progress with predicted clearance to spare.

        Suppress requests that can't see an intersection in the current
        rollout. Use estimated arrival risk, never true course dimensions.
        """
        c=self.cfg
        if not c.progress and not c.terminal:return None
        n,age,eta,risk=self.transition
        crossing=torch.from_numpy(t)
        offset=torch.from_numpy(e).norm(dim=-1)
        margin=c.slack-offset-c.caution*risk
        supported=(n>=3)&(crossing>.0)
        trust=(margin/.20).clamp(0.,1.)*supported*((.30-age)/.20).clamp(0.,1.)
        # Only accelerate if the second opening also looks reachable,
        # except at the finish. Large lateral corrections take priority.
        room=((5.7-s[:,7])/1.15).clamp(0.,1.)
        amount=torch.where(k==7,torch.full_like(room,c.terminal),c.progress*trust[:,1])
        return (amount*room*trust[:,0]).numpy()

    def limit_turn(self,s,a,t,e,g):
        """Ask for more time only when there is little lateral authority left.

        If the displacement to the predicted opening is in the same direction
        as a near-saturated lateral command, increasing that command cannot
        help much. Use the larger of this and the normal climb adjustment.
        """
        from spacing import Vertical
        c=self.cfg
        out=Vertical()(s,a,t,e,g) if c.climb else a.clone()
        if c.lateral:
            tau=torch.from_numpy(t)
            side=torch.from_numpy(e[:,:,0])
            turning=(a[:,1:2]*side.sign()-c.saturation)/.22
            reach=((tau-.24)/.36).clamp(0.,1.)
            need=((side.abs()-c.miss)/.18).clamp(0.,1.)
            weight=(turning.clamp(0.,1.)*reach*need).amax(1)
            weight*=((s[:,7]-2.05)/.80).clamp(0.,1.)
            out[:,0]=torch.minimum(out[:,0],(a[:,0]-c.lateral*weight).clamp_min(-.4))
        return out

    @torch.no_grad()
    def __call__(self,s,g,a,k,counts):
        c=self.cfg
        depth=(g[:,:,0]-s[:,0:1]).clamp_min(0.)
        vx=s[:,7:8]
        cached=getattr(self,'transition',None)
        n,age,eta,estimate=cached if cached is not None else self.forecast(s,g,k,counts)
        self.transition=None
        evidence=((age-c.age)*2.5).clamp(0.,1.)
        pressure=((estimate-c.onset)/.28).clamp(0.,1.)
        pressure=torch.where(n==0,torch.ones_like(pressure),pressure)*evidence
        authority=((vx[:,0]-c.floor)*.8).clamp(0.,1.)
        factor=torch.maximum(pressure[:,0],c.second*pressure[:,1]*evidence[:,0]*(k<7))
        brake=c.gain*factor*authority
        out=a.clone()
        out[:,0]=torch.minimum(a[:,0],(a[:,0]-brake).clamp_min(-.32))
        if c.cost>0:
            # Smooth cap on the projected speed toward uncertain gates.
            # If the next gate has never been seen, allow a nominal spacing.
            # This horizon is fixed across gaps. It does not read a dropout flag.
            d=torch.where(n>0,depth,torch.zeros_like(depth))
            d[:,1]=torch.where((n[:,1]==0)&(n[:,0]>0),depth[:,0]+3.65,d[:,1])
            proposed=d/(c.horizon-age).clamp_min(.4)
            desired=proposed.clamp(c.floor,5.)
            # Approximate normalized acceleration needed to meet the reference.
            upper=((desired-vx)*.55+.16*vx/6.).clamp(-.50,1.)
            weight=(pressure*c.cost).clamp(0.,1.)
            weight[:,1]*=evidence[:,0]*(k<7)
            reduction=(weight*(out[:,0:1]-upper).clamp_min(0.)).amax(1)
            out[:,0]-=reduction
        if c.cruise:
            # With a mature stale track the amount subtracted by the previous
            # rule can be smaller than the actor's request to accelerate.
            # Hold a slow approach until a fresh observation or low error.
            active=((estimate[:,0]-c.onset_cruise)/.16).clamp(0.,1.)
            active=torch.where(n[:,0]==0,torch.ones_like(active),active)*evidence[:,0]
            cap=(.55*(c.cruise-vx[:,0])+.16*vx[:,0]/6.).clamp(-.42,1.)
            out[:,0]-=active*(out[:,0]-cap).clamp_min(0.)
        if self.logs is not None:
            self.logs.append((n.clone(),age,eta,estimate,a,out))
        return out.contiguous()
