"""Check the train/eval state bridge, timing interpolation and the fixed ablation."""
import torch,numpy as np,sys
from confidence_model import features,at_horizon,load
from world import sequence,load_world,W
from arrival import Arrival,Settings
from governor import Caution

@torch.no_grad()
def test_known(seed):
    e,y,n,layout,valid=torch.load('observations.pt',map_location='cpu',weights_only=True,mmap=True)
    pick=torch.where(valid & (n>=10))[0][:128]
    assert len(pick)==128
    data=e[pick]
    w=load_world(f'gate-320-{seed}.pt')
    head=load(seed)
    z,t,d,p=sequence(data)
    allh=w.gru(w.encoder(z))[0]
    # Re-create observations at the actual tick. Only update the GRU on a
    # sighting. This checks how old measurements after a gap are encoded.
    state=torch.zeros(128,1,W)
    err=0.
    for tick in range(1+int(torch.round(data[:,9,0].max()*10))):
        matches=(torch.round(t[:,:,0]*10)==tick)&(torch.arange(t.shape[1])[None,:]<n[pick,None])
        i,j=torch.where(matches)
        measurement=torch.zeros(128,1,14)
        measurement[i,0]=torch.cat([p[i,j],data[i,j,4:6],torch.ones(len(j),1),
                                    data[i,j,1:4],data[i,j,9:]],1)
        state=w.step(state,measurement)
        h=state[i,0,8:328]
        if len(i):
            err=max(err,float((h-allh[i,j]).abs().max()))
            out=head(features(h,j+1))
            assert torch.all(out.diff(dim=-1)>=0.) and torch.isfinite(out).all()
            assert torch.allclose(at_horizon(out,torch.ones(len(i))*1.65),.5*(out[:,1,16,1]+out[:,1,17,1]),atol=2.e-5)
    assert err<2.e-5,err
    print('prefix and streaming hidden states agree',err,flush=True)

@torch.no_grad()
def test_table():
    # Controlled input fixtures. No scores use these states.
    gen=torch.Generator().manual_seed(314)
    x=lambda *dims:torch.rand(*dims,generator=gen)
    s=x(512,17);s[:,7]*=6
    g=x(512,2,W);g[:,:,0]*=10;g[:,:,-1]*=3
    k=(x(512)*8).long()
    counts=(x(512,10)*21).long()
    a=x(512,3)*2-1
    old=Caution(.52,.30,.72)(s,g,a,k,counts)
    reference=Arrival(62,Settings(mix=0))(s,g,a,k,counts)
    err=(old-reference).abs().max().item()
    assert err<3.e-7
    print('count-only default check',err,flush=True)
@torch.no_grad()
def test_equilibrium():
    w=load_world('gate-320-162.pt')
    gen=torch.Generator().manual_seed(139)
    v=Arrival(62,Settings(contraction=.88,anchor_from=-1.))
    s=torch.zeros(16,17); s[:,7]=3.2
    raw=torch.rand(16,2,W,generator=gen)
    raw[:,:,0]=4.8
    raw[:,:,7]+=4
    raw[:,:,-2:]=1.
    before=raw.clone()
    k=torch.zeros(len(s),dtype=torch.long)
    counts=torch.ones(16,10,dtype=torch.long)*7
    plan=v.aim(raw,None,k,s,counts)
    assert torch.equal(raw,before)
    assert torch.equal(plan[:,:,8:],raw[:,:,8:])
    assert torch.equal(plan[:,:,0],raw[:,:,0])
    center=raw[:,:,1:3]-raw[:,:,5:7]
    for i in range(21):
        expected=center+.12*(raw[:,:,1:3]-center)
        assert (plan[:,:,1:3]-expected).abs().max()<2.e-6
        raw,plan=w.step(raw),w.step(plan)
    print('planned center is invariant over 2 s of gate motion')

if __name__=='__main__':
    test_table()
    test_equilibrium()
    for seed in map(int,sys.argv[1:] or ['162']):test_known(seed)
