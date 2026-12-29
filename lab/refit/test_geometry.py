"""Numerical and causality checks independent of the racing scores."""
import numpy as np
import torch
from . import geometry as G
from crossgate.observer import advance

def ideal():
    n,h=4,28
    g=torch.tensor([[10.,1.3,.5,.78,.24,.21,.12,2.7]],dtype=torch.double).expand(n,-1).clone()
    g[:,7]+=torch.arange(n)*.37
    g[:,0]+=torch.arange(n)*.2
    q=torch.tensor([.95,1.,1.05,1.03],dtype=g.dtype)
    t=-torch.arange(h,dtype=g.dtype)*.1
    dt=t[None].expand(n,-1)
    truth=advance(g[:,None],dt.unsqueeze(-1))
    ego=torch.stack([9.2+3.6*t,.1*t,.4*t.cos()],1).expand(n,-1,-1)
    d=(truth[:,:,:3]-ego)/q[:,None,None]
    return g,q,(dt,d,ego,torch.ones_like(dt,dtype=torch.bool))

def jacobian():
    g,q,obs=ideal()
    z=G.state(g)
    torch.testing.assert_close(G.view(z),g)
    z[:,7]=q
    J,r,w=G.system(z,*obs)
    assert r.abs().max()<1e-12
    for i in range(z.shape[-1]):
        step=torch.zeros_like(z)
        step[:,i]=1.e-6
        dr=(G.system(z+step,*obs)[1]-G.system(z-step,*obs)[1])/2.e-6
        torch.testing.assert_close(dr,J[...,i],atol=3e-8,rtol=1e-7)
    prior=g.clone()
    prior+=torch.tensor([.042,.017,.012,-.01,.02,.03,-.006,.04])
    fit,info=G.adjust(prior,obs)
    recovered=info[:,11]*G.UNITS[7]+1.
    assert (recovered-q).abs().max()<.01 and fit.sub(g).abs().mean()<.005
    assert info.shape==(4,13)
    check,_=G.adjust(prior,(*obs[:-1],torch.zeros_like(obs[3])))
    torch.testing.assert_close(check,prior)
    ix=torch.tensor([2,0,1,3])
    out,b=G.adjust(prior[ix],tuple(v[ix] for v in obs))
    torch.testing.assert_close(out,fit[ix])
    torch.testing.assert_close(b,info[ix])

def linear():
    rng=np.random.default_rng(22974)
    A=rng.normal(size=(5,44,9))
    A[1:3,:,8]=A[1:3,:,4]+.0008*A[1:3,:,8]
    b=rng.normal(size=(5,44))
    x,c=G.solve(torch.from_numpy(A),torch.from_numpy(b))
    assert c.min()>0.
    for i in range(len(x)):
        target=np.linalg.lstsq(A[i],b[i],rcond=None)[0]
        assert np.allclose(x[i].numpy(),target,rtol=3.e-6,atol=1.e-7)

def causal():
    rng=torch.Generator().manual_seed(427785)
    data=torch.randn(3,28,14,dtype=torch.double,generator=rng)
    stamps=torch.arange(28,dtype=data.dtype)*.1
    data[:,:,0]=stamps
    data[:,12:,0]+=.5
    data[:,:,9:12]=data[:,0:1,9:12].clone()
    true=data[:,:,1:4].clone()
    for j in range(1,28):
        if j==12:continue
        vel=torch.cat([torch.zeros_like(data[:,:1,0]),data[:,j-1,4:6]],1)
        before=data[:,j-1,1:4]+.1*(vel-data[:,j,9:12])
        data[:,j,1:4]=.24*before+.76*true[:,j]
    torch.testing.assert_close(G.undo(data),true)
    count=torch.tensor([0,13,22])
    prefix=G.restrict(G.observations(data),count)
    data[torch.arange(28)[None]>count[:,None]]=float('nan')
    partial=G.restrict(G.observations(data),count)
    for a,b in zip(prefix,partial):torch.testing.assert_close(a,b)

if __name__=='__main__':
    torch.set_num_threads(1)
    jacobian()
    linear()
    causal()
    print('Checked Jacobian, scales, recovery, missing data, permutation, least squares, reset and causality.')
