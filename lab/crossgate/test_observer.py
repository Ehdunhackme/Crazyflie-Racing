"""Independent time, permutation and prefix checks on development tracks."""
import torch
from world import load_world,weights,W
from .observer import advance,describe,CourseReadout,Filter,neighbors
from .prefixes import chunk,pull,features
from .fit import criterion

@torch.no_grad()
def geometry():
    z=torch.randn(420,8)
    z[:,7]=torch.rand(420)*5.+1.
    n=torch.randint(0,29,(420,))
    t=torch.rand(420,1)*6.
    dx=advance(z,t)
    err=(describe(z,n)-describe(dx,n)).abs().max().item()
    assert err<4.e-6,err
    assert torch.allclose(advance(dx,-t),z,rtol=2.e-5,atol=5.e-6)
    model=CourseReadout()
    torch.nn.init.normal_(model.delta[-1].weight,0.,.035)
    gate=z[:16]
    h=torch.randn(16,320)
    c=torch.zeros(16,3)
    ctx=describe(z[:112],n[:112]).view(16,7,-1)
    ref=model(gate,h,c,n[:16],ctx)
    alt=model(gate,h,c,n[:16],ctx[:,torch.randperm(7)])
    assert (ref-alt).abs().max()<2.e-6
    ctx[ctx[...,4]<5]=0.
    assert (ref-model(gate,h,c,n[:16],ctx)).abs().max()==0.
    assert (ref-model(gate,h,c,n[:16],ctx*0)).abs().max()>1.e-5
    scene=torch.arange(8).reshape(1,8,1)
    others=neighbors(scene,torch.zeros(8,dtype=torch.long),torch.arange(8))
    assert all(set(a[:,0].tolist())==set(range(8))-{i} for i,a in enumerate(others))
    print('peak amplitude invariance',err,'permutation error',(ref-alt).abs().max().item())

@torch.no_grad()
def stream():
    # Earlier training trajectories, including simultaneous observations.
    data=torch.load('observations.pt',map_location='cpu',weights_only=True,mmap=True)
    courses,size=torch.unique_consecutive(data[3],return_counts=True)
    take=24
    end=int(size[:take].sum())
    groups=[f[:end] for f in data]
    events,y,length,layout,valid=groups
    gru=load_world(weights(62))
    model=CourseReadout()
    current=Filter(gru,model)
    other=CourseReadout(range_fit=True)
    torch.nn.init.normal_(other.delta[-1].weight,0.,.04)
    withctx=Filter(gru,other)
    h0=torch.zeros(take,8,W)
    h=h0.clone()
    z=h0.clone()
    cache=chunk(*groups,gru,torch.Generator().manual_seed(1512))
    g,hidden,c,n,inputs,optical,_=pull(cache,torch.arange(len(cache['g'])))
    expected=other(g,hidden,c,n,inputs,optical)
    counts=size[:take]
    off=counts.cumsum(0)-counts
    race=torch.repeat_interleave(torch.arange(take),counts)
    slot=torch.arange(end)-off[race]
    row=torch.repeat_interleave(torch.arange(end),5-valid.long())
    assert torch.equal(cache['course'],layout[row])
    # Replay real timestamps. Do not query if an observation occurs later.
    history=torch.zeros(take,8,dtype=torch.long)
    cursor=(events[:,:,0]*10).round().long()
    ok=torch.arange(events.shape[1])[None]<length[:,None]
    checks=0
    worst=0.
    for tick in range(int(cursor[ok].max())+1):
        i,j=torch.where((cursor==tick)&ok)
        part=events[i,j]
        m=torch.zeros(take,8,14)
        m[race[i],slot[i]]=torch.cat(
            [part[:,1:4]+part[:,6:9],part[:,4:6],torch.ones(len(i),1),part[:,1:4],part[:,9:]],1)
        history[race[i],slot[i]]+=1
        h0=gru.step(h0,m)
        h=current.step(h,m)
        z=withctx.step(z,m)
        assert torch.equal(h0,h)
        assert torch.equal(h0,withctx.raw)
        assert torch.equal(h0[...,8:],z[...,8:])
        assert torch.equal(history,withctx.count)
        query=(cache['time']*10).round().long()==tick
        if not query.any():continue
        checks+=int(query.sum())
        group,plane=race[row[query]],slot[row[query]]
        assert torch.equal(history[group,plane],n[query])
        measured=z[group,plane,:8]
        err=(measured-expected[query]).abs().max().item()
        worst=max(worst,err)
        cmp=neighbors(describe(h0,history),group,plane)
        cmp[cmp[...,4]<5]=0.
        assert torch.allclose(cmp,inputs[query],rtol=1.e-5,atol=2.e-5)
        assert err<2.e-4,(tick,err)
    assert checks==len(row)
    before=withctx.raw.clone()
    after=withctx.step(z)
    assert torch.equal(before,withctx.raw)
    assert torch.allclose(advance(z[...,:8],.1),after[...,:8],rtol=1.e-6,atol=1.e-6)
    print('sequential/offline',checks,'max absolute disagreement',worst)

def gradients():
    model=CourseReadout()
    torch.nn.init.normal_(model.delta[-1].weight,0.,.03)
    g=torch.randn(72,8)
    g[:,7]=2.7
    n=torch.randint(1,27,(72,))
    args=(g,torch.randn(72,320),torch.randn(72,3),n,torch.stack([describe(g,n)]*7,1))
    y=g.clone()
    y[:,7]+=1.
    loss=criterion(model(*args),y,g)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in model.parameters())
    assert model.pool[-1].weight.grad.abs().sum()>0
    print('parameters',sum(p.numel() for p in model.parameters()),'objective verified')

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(451)
    geometry()
    stream()
    gradients()
