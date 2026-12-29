"""Independently reproduce the regularized calibration from the raw design matrix."""
import numpy as np
import torch
from .scale import contribution,summary,DIM

def test():
    rng=np.random.default_rng(71821)
    n,m=64,22
    x=np.cumsum(rng.uniform(.15,.55,(n,m)),axis=1)
    X=rng.uniform(9.5,12.,(n,1))
    ratio=.75/rng.uniform(.695,.805,(n,1))
    d=(X-x)*ratio+rng.standard_normal((n,m))*.06
    z=x+d
    world,depth,truth=[torch.tensor(a) for a in (z,d,X)]
    stats=contribution(world,depth).cumsum(1)
    out=summary(stats,world,depth,truth).numpy()
    expect=[]
    for i in range(n):
        for j in (1,2,5,10,m):
            for k in range(2):
                wt=np.minimum(1.,4./np.maximum(.2,d[i,:j]))**(3*k)
                A=np.vstack([np.c_[np.ones(j),x[i,:j]]*np.sqrt(wt[:,None]),[0.,1.4**.5]])
                b=np.r_[z[i,:j]*np.sqrt(wt),0.]
                beta=np.linalg.lstsq(A,b,rcond=None)[0][1].clip(-.10,.10)
                alpha=np.average(z[i,:j]-beta*x[i,:j],weights=wt)
                est=alpha/(1.-beta)
                expected=np.array([4.*(est-X[i,0]),8.*beta]).clip(-5.,5.)
                expect.append(np.max(np.abs(out[i,j-1,k*6:k*6+2]-expected)))
    gap=max(expect)
    assert gap<1.e-6 and out.shape==(n,m,DIM) and np.isfinite(out).all(),gap
    assert np.abs(out[:,0,1]).max()<1.e-9
    print(len(expect),'weighted fits, max channel error',gap)

if __name__=='__main__':test()
