"""Test the thrust available for attitude changes. No changes to the plant.

A bound on climb computed from the existing motor mixer at decision time.
The same motor commands, tilt rule and limits are used in every simulation.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Limit:
    strength:float=0.
    lean:float=0.
    floor:float=-.25
    check:float=0.

def loads(s,u):
    w,x,y,z=s[:,3:7].unbind(1)
    vx,vy,vz=s[:,10:13].unbind(1)
    tx=2*(w*y-x*z)
    ty=-2*(w*x+y*z)
    up=(1.-2.*(x*x+y*y)).clamp_min(.65)
    pitch=.045*(.60*u[:,0]-tx)-.0047*vy
    roll=.045*(.60*u[:,1]-ty)+.0047*vx
    yaw=-.02*z-.0045*vz
    delta=torch.stack((roll-pitch+yaw,-roll-pitch-yaw,-roll+pitch+yaw,roll+pitch-yaw),1)
    return up,delta

def limit(s,u,rule,lib=None):
    if rule.check:
        from governor import reserve
        return reserve(s,u,lib,threshold=rule.check)
    if not rule.strength and not rule.lean:return u
    up,delta=loads(s,u)
    # Estimate the vertical component at the current and requested tilt.
    # At high bank, holding altitude costs more total thrust.
    target=(1.-.36*u[:,:2].square().sum(1)).clamp_min(.65**2).sqrt()
    eff=up-rule.lean*(up-target).clamp_min(0.)
    room=.115-rule.strength*delta.amax(1)
    top=((4.*room*eff/.027-9.81)/6.).clamp(rule.floor,1.)
    return torch.cat((u[:,:2],torch.minimum(top,u[:,2])[:,None]),1)
