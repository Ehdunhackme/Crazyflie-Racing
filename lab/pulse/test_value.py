"""Check the blocked bootstrap against literal indexing on synthetic values."""
import numpy as np
from .value import counts,BOOT,R

def test():
    rng=np.random.default_rng(36166)
    use=rng.random((5,1024))<.82
    terms=rng.normal(size=(5,1024,6))
    x,ci=counts(terms,use)
    assert np.allclose(x,terms[use].mean(0),atol=1.e-12,rtol=0.)
    seed=np.random.default_rng(BOOT)
    mem=[]
    for _ in range(R//100):
        s=seed.multinomial(5,np.full(5,.2),size=100)
        u=seed.multinomial(128,np.full(128,1./128),size=(100,8))
        for a,b in zip(s,u,strict=True):
            ids=np.repeat(np.arange(5),a)
            ind=np.repeat(np.arange(1024),b.ravel())
            assert (np.bincount(ind//128)==128).all()
            # Integer multiplicities reused for every measure.
            take=np.ix_(ids,ind)
            value=np.where(use[take][...,None],terms[take],0.).sum((0,1))/use[take].sum()
            mem.append(value)
    exact=np.percentile(mem,[2.5,97.5],axis=0).T
    err=np.abs(exact-ci).max()
    print(R,'draws, maximum endpoint difference',err)
    assert err<1.e-12

if __name__=='__main__':test()
