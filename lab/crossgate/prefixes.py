"""Supervised auxiliary data from the earlier observer's training tracks.

No control outcomes. A context row is selected by the time of the most
recent sighting of a target. Whole layouts are held out.
"""
import torch
from world import load_world,weights,sequence
from .observer import advance,describe
from . import scale

def features(batch,gru):
    u,t,d,p=sequence(batch)
    h=gru.gru(gru.encoder(u))[0]
    delta,v,c,w=gru.decode(h,d)
    return h,delta,torch.cat([p+delta,v,c,w],-1),t.squeeze(2)

def prefix_index(lens,valid,rng):
    # Use four fixed prefixes to compare to the existing validation report.
    n=len(lens)
    f=(torch.arange(5)+torch.rand(n,5,generator=rng))*.2
    f[valid,:4]=(torch.arange(4)+.5)*.25
    counts=(lens[:,None]*f).long()+1
    source,index=torch.where(torch.arange(5)[None]<(5-valid.long()[:,None]))
    return source,counts[source,index]-1

def support_index(times,layout,lens,source,ix):
    """Find siblings and the last available detection in each sibling.

    slot is internal acquisition order. No gate index is sent to the network.
    """
    unique,groups,size=torch.unique_consecutive(layout,return_inverse=True,return_counts=True)
    assert len(set(unique.tolist()))==len(unique) and size.max()<=8
    grid=torch.full((len(unique),8),-1,dtype=torch.long)
    ids=torch.arange(len(layout))
    slot=ids-(size.cumsum(0)-size)[groups]
    grid[groups,slot]=ids
    other=torch.arange(7)[None]
    siblings=grid[groups[source,None],other+(other>=slot[source,None]).long()]
    assert (siblings!=source[:,None]).all()
    query_time=times[source,ix]
    # Padded tails can contain zeros. Only count genuine observations.
    before=times[siblings]<=query_time[:,None,None]
    before&=torch.arange(times.shape[1])[None,None]<lens[siblings,None]
    count=before.sum(-1)*(siblings>=0)
    return siblings,count

def chunk(tracks,truth,lens,layout,valid,gru,rng):
    h,delta,g,t=features(tracks,gru)
    row,j=prefix_index(lens,valid,rng)
    idx,n=support_index(t,layout,lens,row,j)
    ctx=describe(g[idx,(n-1).clamp_min(0)],n)
    ctx=torch.where((n>=5)[...,None],ctx,0.)
    distance=tracks[:,:,1]
    world=distance+tracks[:,:,6]
    sums=scale.contribution(world,distance).cumsum(1)
    optical=scale.summary(sums[row,j],world[row,j],distance[row,j],g[row,j,0])
    p,c,v,w=truth[row].split([3,2,2,1],1)
    actual=advance(torch.cat([p,v,c,w],1),t[row,j,None])
    return dict(optical=optical,g=g[row,j],h=h[row,j].half(),delta=delta[row,j],
                n=j+1,context=ctx,true=actual,course=layout[row],
                time=t[row,j],valid=valid[row])

@torch.no_grad()
def prepare(seed,limit=0):
    blob=torch.load('observations.pt',weights_only=True,map_location='cpu',mmap=True)
    tracks,truth,lens,layout,valid=blob
    assert len(tracks)==59868 and int(valid.sum())==7471
    assert not set(layout[valid].tolist())&set(layout[~valid].tolist())
    assert (layout[1:]>=layout[:-1]).all() and (lens>=2).all()
    index=torch.unique_consecutive(layout,return_counts=True)[1]
    cuts=[0,*index.cumsum(0)[47::48].tolist()]
    if cuts[-1]!=len(tracks):cuts.append(len(tracks))
    if limit:
        cuts=cuts[:limit+1]
    k=cuts[-1]
    total=k*5-int(valid[:k].sum())
    batch={}
    cursor=0
    rng=torch.Generator().manual_seed(90141)
    gru=load_world(weights(seed))
    for a,b in zip(cuts,cuts[1:]):
        part=chunk(*(x[a:b] for x in blob),gru,rng)
        n=len(part['n'])
        if not batch:
            batch={name:torch.empty(total,*val.shape[1:],dtype=val.dtype)
                   for name,val in part.items()}
        for name,arr in batch.items():
            arr[cursor:cursor+n]=part[name]
        cursor+=n
    assert cursor==total and int(batch['valid'].sum())==4*int(valid[:k].sum())
    assert (batch['context'][...,4].eq(0)|batch['context'][...,4].ge(5)).all()
    return batch

def pull(batch,idx,mask=False):
    support=batch['context'][idx]
    if mask:support=torch.zeros_like(support)
    return (batch['g'][idx],batch['h'][idx].float(),batch['delta'][idx],
           batch['n'][idx],support,batch['optical'][idx],batch['true'][idx])
