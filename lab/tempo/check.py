"""Zero-perturbation replay, training score and state restoration checks."""
import time
import numpy as np
import torch
from refit.validation import policy
from refit.recovery import estimator,pilot
from fleet import Fleet
from branches.sim import Branch
from course import starts
from .layout import CHECK,check
from .branch import Final,endpoint,collect
from .command import SPAN,EVERY,SIZE,Advantage,D

def exact():
    m=np.zeros((5,6))
    m[:,1]=[0,1,2,3,0]
    m[:,3]=[3.6,2.2,3.1,3.2,3.6]
    s=np.zeros((5,17))
    s[:,0]=8.
    s[:,7]=[6.,5.,4.,4.,3.]
    c=np.zeros((5,8,5))
    c[:,0,0]=1.9
    c[:,0,4]=-1. # old gate, always ignored
    c[0,1,0]=3.4
    c[0,1,4]=.30
    c[1,1,0]=2.198
    c[1,1,4]=.50
    c[3,1,0]=3.10
    c[3,1,4]=-.5
    cost=Final(s,m,c).outcome(20)
    assert np.allclose(cost[:,0],[2.+.06-.015,2.+1.40,0.,-1.92,2.-.03])
    assert np.allclose(cost[:,2],[0.,0.,1.,1.,0.])
    assert np.allclose(cost[:,5],[.3,.5,1.,-.5,1.])
    z=torch.randn(30,D)
    net=Advantage()
    loss=(net(z)-.04).square().mean()
    loss.backward()
    assert all(torch.isfinite(x.grad).all() for x in net.parameters())

def run():
    torch.set_num_threads(1)
    exact()
    check()
    start=time.perf_counter()
    spec=policy('joint','guarded')
    seed=62
    init,net=estimator(spec,seed)
    base=Fleet()
    sim=Branch()
    try:
        for j,size in enumerate((0.,SIZE)):
            b=CHECK[j]
            v=2.
            q=16
            pilot(spec,seed)(base,b,v,q)
            expected=endpoint(base)
            x,done,meta=collect(sim,init,net,b,v,q,spec,np.random.default_rng(354011),2,size,True)
            expected.identical(done,np.ones(128,dtype=bool))
            schedule=torch.as_tensor(starts(b))[x.lane]
            overlaps=((x.time<schedule)&(x.time+SPAN>schedule+1)).sum()
            assert overlaps>0 and (x.time%EVERY==2).all() and len(set(zip(x.time.tolist(),x.lane.tolist())))==len(x.lane)
            if not size:
                assert not x.target.any() and not x.move.any()
            else:
                assert int((x.move.abs()>.05).sum())>250 and x.target[:,0].std()>.002
                assert set(x.plus.tolist())=={0,1}
            print('power',size,'exact main-line match',meta,'overlaps',int(overlaps),
                'seconds',round(time.perf_counter()-start,2),flush=True)
    finally:sim.close()

if __name__=='__main__':run()
