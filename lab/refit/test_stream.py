"""Offline prefixes against the streaming filter. Only the validation split."""
import argparse
import torch
from world import W,load_world,weights
from .screen import parts
from .stream import Refine,load_gain
from .gain import Gain,features
from . import geometry as G
from crossgate.pilot import readout

def packet(x):
    return torch.cat([x[:,1:4]+x[:,6:9],x[:,4:6],torch.ones_like(x[:,:1]),
                      x[:,1:4],x[:,9:]],1)

@torch.no_grad()
def compare(seed,series=None):
    torch.manual_seed(766021)
    head=load_gain(series,seed) if series else Gain()
    data=next(parts(seed,quality=True))
    x,_,n,layout,valid=torch.load('observations.pt',weights_only=True,map_location='cpu',mmap=True)
    ix=torch.where(valid & torch.isin(layout,data['course'].unique()))[0]
    _,lane,nums=torch.unique_consecutive(layout[ix],return_counts=True,return_inverse=True)
    slot=torch.arange(len(lane))-(nums.cumsum(0)-nums)[lane]
    assert (nums<=8).all() and torch.equal(layout[ix].repeat_interleave(4),data['course'])
    tick=10.*x[ix,:,0]
    use=torch.arange(G.WINDOW)[None]<n[ix,None]
    assert (tick[use]-tick[use].round()).abs().max()<1.e-4
    ticks=tick.round().long()
    sample=(data['time']*10).round().long()
    model=Refine(load_world(weights(seed)),readout('trained','shared',seed),head)
    state=torch.zeros(len(nums),8,W)
    target=head(data['shared'],data['geom'],data['quality'])
    online=torch.zeros_like(target)
    seen=0
    for t in range(int(ticks[use].max())+1):
        step=torch.zeros(len(nums),8,14)
        i,j=torch.where(use & (ticks==t))
        step[lane[i],slot[i]]=packet(x[ix[i],j])
        state=model.step(state,step)
        frozen=model.filter.count.clone()
        model.step(state)
        assert model.tick==t+1 and torch.equal(model.filter.count,frozen)
        query,=torch.where(sample==t)
        r=lane[query//4]
        c=slot[query//4]
        assert torch.equal(model.filter.count[r,c],data['n'][query])
        online[query]=state[r,c,:8]
        seen+=len(query)
    err=(online-target).abs()
    print('prefixes',seen,'max',err.max().item(),'mean',err.mean().item())
    assert seen==len(sample) and err.max()<.001 and err.mean()<1.e-5
    # Include more events than the archive buffer can store.
    model=Refine(load_world(weights(seed)),readout('trained','shared',seed),head)
    extra=x[ix[:3],:20].repeat(1,2,1)
    extra[:,:,0]=torch.arange(40)*.1
    state=torch.zeros(3,8,W)
    for frame in extra.unbind(1):
        m=torch.zeros(3,8,14)
        m[:,3]=packet(frame)
        state=model.step(state,m)
    r,c,prior,proposal,signals=model.last
    obs=tuple(h[:,:28] for h in G.restrict(G.observations(extra),torch.full((3,),39)))
    fit,e=G.adjust(prior,obs)
    torch.testing.assert_close(fit,proposal,atol=2.e-4,rtol=1.e-4)
    torch.testing.assert_close(features(prior,fit,obs,e),signals,atol=.002,rtol=.001)
    print('long tracks and imagination OK')

if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('--series')
    p.add_argument('--seed',type=int,default=62)
    a=p.parse_args()
    compare(a.seed,a.series)
