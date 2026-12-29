"""Signals at the moment a pace decision is made. No training labels."""
import torch
from torch import nn
from branches.track import PREVIEWS
from crossgate.finish import project
from refit.reserve import required

SIZE=.34
WIDTH=2
SPAN=16
EVERY=8
D=15+3+3+3+3+9+2*21+2

def features(x,tape,action,bias):
    s=x.state
    # 2 positions, 3 attitude coefficients, velocity, rates and 4 rotors.
    vehicle=torch.cat((s[:,1:3]-s.new_tensor([[0.,2.1]]),s[:,4:7]*3.,
        (s[:,7:10]-s.new_tensor([[4.,0.,0.]]))*.55,s[:,10:13]/5.,(s[:,13:17]-.25)*12.),1)
    status=torch.stack((x.passed.float()*.25-1.,(x.passed==0).float(),
                        (x.passed>=5).float()),1)
    nominal=tape.u[:,:3].flatten(1)
    a=x.gates
    rel=(a[:,:,:3]-s[:,None,:3])*a.new_tensor([.25,1.,1.])
    have=tape.seen
    # Movement before the first return, spread and the local time derivative.
    present=torch.stack([x.count.float()*.07,have,tape.age,(tape.t>0).float(),
                          tape.t,tape.spread*4.,tape.err.norm(dim=2)*5.,
                          a[:,:,7]*.3],-1)
    # 3 + 2 + 2 + 8 + 2 + 2 + 2 = 21 per upcoming gate.
    trend=a[:,:,3:5]*.7
    how=a[:,:,5:7]*3.
    drift=rel[:,:,1:3]-tape.t[:,:,None]*s[:,None,8:10]
    gate=torch.cat((rel,trend,how,present,tape.err*4.,tape.slope*2.,drift),2)
    gate=gate*have[:,:,None]
    guard=torch.stack([torch.from_numpy(required(tape,k)).float()*4. for k in (0,4)],1)
    y=torch.cat((vehicle,bias*10.,action,x.previous,status,nominal,gate.flatten(1),guard),1)
    assert y.shape==(len(s),D)
    return y.clamp(-5.,5.)

def pulse(lib,net,x,action,amount):
    mask=amount!=0.
    if not bool(mask.any()):return action
    changed=action.clone()
    changed[:,0]+=amount
    proposed=project(lib,net,x.state,changed,PREVIEWS['common'])
    return torch.where(mask[:,None],proposed,action)

class Advantage(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(D,96),nn.SiLU(),nn.Linear(96,64),
                                nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.core[-1].weight)
        nn.init.zeros_(self.core[-1].bias)
    def forward(self,z):
        # Values are in units of 50 ms.
        return self.core(z)*.05
