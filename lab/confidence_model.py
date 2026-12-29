"""Quantile decoder for the frozen gate world model.

The observer state is causal. A prediction for an unseen gate is never used.
Two error definitions isolate the effect of uncertain crossing time.
"""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

HORIZONS=31
REFERENCE_V=3.8
QUANTILES=(.5,.9,.975)
class Envelope(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(322,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),
                               nn.Linear(128,2*HORIZONS*len(QUANTILES)))
    def forward(self,x):
        # Increasing quantiles, independent of any ordering over time.
        # Error can shrink at certain phases of a periodic motion.
        raw=self.mlp(x).reshape(-1,2,HORIZONS,len(QUANTILES))
        return (.1*F.softplus(raw)).cumsum(-1)

def features(hidden,n):
    assert hidden.shape[-1]==320
    # The training tracks stop after 28 sightings.
    count=n.reshape(-1,1).float().clamp(0.,28.)
    return torch.cat([3.*hidden,count/14.-1.,count.log1p()-.75],1)

def score(pred,y):
    tau=pred.new_tensor(QUANTILES)
    d=y.unsqueeze(-1)-pred
    return torch.maximum(tau*d,(tau-1)*d)

def load(seed):
    d=Envelope()
    d.load_state_dict(torch.load(Path(f'envelope-{seed}.pt'),map_location='cpu',weights_only=True))
    return d.requires_grad_(False).eval()

def at_horizon(quantiles,t,kind=1,level=1):
    # Fractional planned arrival times between two tabulated horizons.
    x=(10*t).clamp(0.,HORIZONS-1)
    lo=x.long()
    hi=(lo+1).clamp(max=HORIZONS-1)
    ids=torch.arange(len(x),device=t.device)
    a=quantiles[ids,kind,lo,level]
    b=quantiles[ids,kind,hi,level]
    return a+(x-lo)*(b-a)
