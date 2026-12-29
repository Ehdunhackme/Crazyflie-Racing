"""Tests against primal KKT conditions and a different state-space solver."""
import argparse,time
import numpy as np
from .box import solve,gram

def verify(scipy=False):
    rng=np.random.default_rng(764555)
    largest=0.
    total=0
    start=time.perf_counter()
    for horizon in [1,4,14,17]:
        n=192
        m=horizon*3
        eye=np.eye(m)
        a=rng.normal(size=(n,4,m))*.2
        a[:32,2:]=0.
        a[32:64,3]=a[32:64,2]
        a[:5]=0.
        diag=np.exp(rng.uniform(-5,-.1,size=(n,4)))
        e=rng.normal(size=(n,4))*.48
        ref=rng.normal(size=(n,m))*.2
        ref[:,::3]+=.5
        lo=-rng.uniform(.015,.6,size=(n,m))
        hi=rng.uniform(.015,.6,size=(n,m))
        hi[40:,::4]=0.
        lo[120:,1::4]=0.
        d=solve(a,e,diag,ref,lo,hi)
        assert ((lo<=d)&(d<=hi)).all()
        rem=(e-np.einsum('nij,nj->ni',a,d))/diag
        kkt=d-np.clip(ref+np.einsum('nij,ni->nj',a,rem),lo,hi)
        assert np.abs(kkt).max()<2e-6
        u=solve(a,e,diag,ref,lo-100,hi+100)
        for i in range(n):
            dense=eye+(a[i].T/diag[i])@a[i]
            rhs=ref[i]+a[i].T@(e[i]/diag[i])
            assert np.max(np.abs(u[i]-np.linalg.solve(dense,rhs)))<1.e-8
            if scipy:
                # BVLS is a primal active-set method operating on [A; I].
                from scipy.optimize import lsq_linear
                b=np.vstack([a[i]/np.sqrt(diag[i])[:,None],eye])
                y=np.r_[e[i]/np.sqrt(diag[i]),ref[i]]
                r=lsq_linear(b,y,bounds=(lo[i],hi[i]),method='bvls',tol=1e-12)
                assert r.success
                largest=max(float(np.max(np.abs(r.x-d[i]))),largest)
        assert largest<2e-6
        total+=n
    print('KKT and dense checks',total,'primal BVLS maximum difference',largest if scipy else 'skipped','wall',time.perf_counter()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scipy',action='store_true')
    verify(p.parse_args().scipy)
