"""Independent expansion of bootstrap replicates, including failed attempts."""
import math
import numpy as np
from .metrics import Crossed,Panel,integer_mean

def test():
    rng=np.random.default_rng(3155)
    s,n,r=5,17,413
    draws=Crossed(n,s,r)
    def generate():
        ok=rng.random(size=(s,n))>.07
        return Panel(np.stack((np.where(ok,8,rng.integers(0,8,size=(s,n))),
                      np.where(ok,1,3),rng.uniform(6.,9.,size=(s,n)),np.full((s,n),29.)),axis=-1))
    a,b=generate(),generate()
    paired=draws.comparison(a,b)
    times=draws.times(a)
    empirical=draws.mean(a.gates-b.gates)
    ratios=[]
    for j in range(r):
        idx=np.ix_(np.repeat(np.arange(s),draws.seed[j]),np.repeat(np.arange(n),draws.layout[j]))
        ts=np.where(a.ok[idx],a.time[idx],np.inf)
        assert np.sort(ts.ravel())[math.ceil(.9*s*n)-1]==times[j]
        keep=a.ok[idx]&b.ok[idx]
        gt=integer_mean(a.gates[idx]-b.gates[idx])
        assert gt==empirical[j]
        if keep.any():ratios.append((a.time[idx]-b.time[idx])[keep].mean())
    assert np.allclose(paired['timeCI'],np.percentile(ratios,[2.5,97.5]))
    assert np.isinf(times).any() and np.isfinite(times).any()
    assert draws.reliability(times,times)['paired90CI'] is None
    assert draws.comparison(a,a)['timeCI']==[0.,0.]
    print('Paired bootstrap and failure ranks match explicit resampling',r)
if __name__=='__main__':test()
