"""Search invariants, no racing on test data."""
import numpy as np
from .learn import *
from .split import check

def test():
    check()
    rng=np.random.default_rng(67273)
    frames=np.stack([orthogonal(rng) for _ in range(48)])
    q=frames.reshape(-1,16,16)
    z=q@q.transpose(0,2,1)
    ii=np.arange(16)
    assert z[:,ii,ii].min()>0
    z[:,ii,ii]=0
    assert np.max(np.abs(z))<1.e-10
    assert abs(frames.std()-1.)<.02 and np.abs(frames.mean())<.01

    # Time is monotone, small margins incur larger loss, and terminating
    # before an opening cannot invent a new crossing.
    h=np.zeros((5,8,5))
    h[:,:,:]=[1.,0.,0.,.75,.4]
    m=np.array([[0,1,8,7,0,0],[0,1,8,8,0,0],[0,1,8,8,0,0],
                [0,3,7,7,0,0],[0,2,0,0,0,0]],float)
    h[2,-1,4]=.2
    h[3,-1,4]=-.001
    h[4,:,0]=0
    r=loss(m,h)
    assert r[0]<r[1]<r[2]<r[3]
    assert abs(r[1]-r[0]-1)<1.e-6
    h[4,:,4]=-1.
    assert r[4]==loss(m,h)[4]
    for mode in METHODS:
        for seed in SEEDS:
            t=coefficients(mode,seed,0)
            y=coefficients(mode,seed,'selected')
            assert len(t)==len(y)==16 and np.isfinite(t+y).all()
            assert (params(y)==components(mode,seed)[2]).all()
    print('training interfaces, loss, perturbations, paired coefficients OK')
if __name__=='__main__':test()
