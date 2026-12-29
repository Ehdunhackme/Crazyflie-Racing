"""Test action identity, limits and a manually advanced no-observation preview."""
import numpy as np
import torch
from .lookahead import Preview,adjust,race,mixed_policy
from .authority import Limit
from .student import Student
from .train import DIR
from .courses import PILOT
from pilot import weights,load_world,physics
from fleet import Fleet

def load_pilot(step=4):
    path=DIR/'pilot'/'swift-imitate-joint-62'/f'policy-{step}.pt'
    net=Student(62)
    net.residual.load_state_dict(torch.load(path,weights_only=True))
    net.limit=Limit(.45)
    return net

def compare(sim,w,net,info,x,bias,cfg):
    # Propagate just the original *first* target analytically, without
    # calling world.step. Use the full actor again for each decision up
    # to the first crossing. Keep the unmodified fast path in the loop.
    s,g,n,u,k=x.state,x.gates,x.count,x.previous,x.passed
    b=bias
    started=g[:,:,1:3]
    frequency=g[:,:,7:8]
    r,v=g[:,:,5:7],g[:,:,3:5]
    seen=g[:,:,-2]
    count=net.uncertainty_state(g,n)
    matched=torch.ones(len(g),dtype=torch.bool)
    tcheck=torch.zeros(len(s))
    miss=torch.zeros(len(s),2)
    maxdiff=0.
    for j in range(cfg.horizon):
        # Do not change the flight used for scoring.
        a=mixed_policy(net,s,g,n,k,u,b,count)
        if matched.any():
            diff=(a[matched]-info.u[matched,j]).abs()
            maxdiff=max(maxdiff,float(diff.max()))
        y=physics(s,info.u[:,j],sim.lib)
        y[:,:3]+=.05*cfg.innovation*b
        y[:,7:10]+=cfg.innovation*b
        b=b*.82
        phi=.1*(j+1)*frequency
        phase=r*phi.cos()+v*phi.sin()/frequency.clamp_min(.1)
        vel=v*phi.cos()-r*frequency*phi.sin()
        p=started+phase-r
        take=matched&(seen[:,0]>.5)&(s[:,0]<g[:,0,0])&(y[:,0]>=g[:,0,0])
        if take.any():
            f=(g[take,0,0]-s[take,0])/(y[take,0]-s[take,0]).clamp_min(.01)
            tcheck[take]=.1*(j+f)
            pre=g[take,0,1:3]-s[take,1:3]
            post=p[take,0]-y[take,1:3]
            miss[take]=pre+(post-pre)*f[:,None]
            matched[take]=False
        g=g.clone()
        g[:,:,1:3]=p
        g[:,:,3:5]=vel
        g[:,:,5:7]=phase
        g[:,:,-1]+=.1*seen
        u,s=info.u[:,j],y
    np.testing.assert_allclose(info.t[:,0],tcheck,atol=2.e-6)
    np.testing.assert_allclose(info.err[:,0],miss,atol=2.e-5)
    assert maxdiff<.0001,maxdiff
    return int((tcheck>0).sum())

@torch.no_grad()
def test():
    torch.set_num_threads(1)
    sim=Fleet()
    w=load_world(weights(62))
    net=load_pilot()
    cfg=Preview(horizon=13,depth=False)
    n=probed=shifted=0
    def collect(t,x,a,bias,info,d):
        nonlocal n,probed,shifted
        assert torch.equal(net.sample(x,bias)[0],info.u[:,0])
        assert np.isfinite(d).all() and (np.abs(info.u.numpy()+d)<=1.+1.e-7).all()
        assert a.isfinite().all() and a.abs().max()<=1.
        n+=1
        shifted+=int((info.t[:,1]>0).sum())
        if t in (6,34,48):probed+=compare(sim,w,net,info,x,bias,cfg)
    m=race(sim,w,net,PILOT[0],2.,16,cfg,collect)
    assert (m[:,1]>0).all() and probed>100 and shifted>200
    print('verified',n,'ticks,',probed,'first gate predictions,',shifted,'second crossings')

if __name__=='__main__':test()
