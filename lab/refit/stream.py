"""Compute a fitted observation update online, once per accepted detection."""
import torch
from crossgate.observer import Filter
from .geometry import WINDOW,observations,restrict,adjust
from .gain import features,Gain

class Refine:
    def __init__(self,gru,shared,head):
        self.filter=Filter(gru,shared)
        self.head=head
        self.tick=0
        self.buffer=None
        self.last=None

    @torch.no_grad()
    def step(self,state,m=None):
        out=self.filter.step(state,m)
        if m is None:return out
        stamp=self.tick*.1
        self.tick+=1
        r,c=torch.where(m[...,5]>.5)
        self.last=None
        if not len(r):return out
        if self.buffer is None:
            # Keep one earlier sighting so the oldest retained update
            # can also be inverted on long tracks.
            self.buffer=m.new_zeros(*m.shape[:2],WINDOW+1,14)
        j=self.filter.count[r,c]-1
        full=j>WINDOW
        if full.any():
            a,b=r[full],c[full]
            self.buffer[a,b,:-1]=self.buffer[a,b,1:]
        j=j.clamp_max(WINDOW)
        u=m[r,c]
        rel=u[:,6:9]
        # Guard against double counting pose. The observation already
        # contains the tracked center in both coordinate systems.
        t=rel.new_full((len(r),1),stamp)
        row=torch.cat([t,rel,u[:,3:5],u[:,:3]-rel,u[:,9:]],1)
        self.buffer[r,c,j]=row
        recent=observations(self.buffer[r,c])
        history=tuple(h[:,:WINDOW] for h in restrict(recent,j))
        prior=out[r,c,:8]
        fit,signals=adjust(prior,history)
        z=features(prior,fit,history,signals)
        self.last=(r,c,prior,fit,z)
        if self.head is None:
            out[r,c,:8]=torch.where((j>=5)[:,None],fit,prior)
        else:
            out[r,c,:8]=self.head(prior,fit,z)
        return out

def load_gain(series,seed):
    net=Gain()
    path=f'refit/{series}/{seed}/model.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.requires_grad_(False).eval()
