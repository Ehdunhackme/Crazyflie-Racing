"""Verify the recourse interval against an independent corner LP."""
import itertools
import numpy as np
from scipy.optimize import linprog
from .pace import fraction

def reference(g,b,c,q,cap,tol):
    h=g.shape[1]
    lhs=[]
    rhs=[]
    for j,corner in enumerate(itertools.product((-1.,1.),repeat=2)):
        row=np.zeros((2,4*h+1))
        row[:,j*h:(j+1)*h]=g
        row[:,-1]=c
        target=b+q*corner
        lhs.extend((row,-row))
        rhs.extend((tol+target,tol-target))
    bounds=[(-cap,cap)]*(4*h)+[(0.,0.)]
    opt=np.zeros(4*h+1)
    opt[-1]=-1.
    def solve():return linprog(opt,np.vstack(lhs),np.hstack(rhs),bounds=bounds,
                                method='highs',options={'primal_feasibility_tolerance':1e-9})
    zero=solve()
    if zero.status==2:return 0.
    assert zero.success
    bounds[-1]=(0.,1.)
    best=solve()
    assert best.success
    return best.x[-1]

def main():
    rng=np.random.default_rng(779007)
    n=144
    g=rng.normal(size=(n,2,7))*.16
    g[:24,1]=.55*g[:24,0]
    g[24:35]=0.
    g[:,0,-2:]=0.
    g[:24,1,-2:]=0.
    b=rng.normal(size=(n,2))*.46
    c=rng.normal(size=b.shape)*.65
    c[43:48]=0.
    q=rng.uniform(0,.33,size=b.shape)
    cap,tol=.84,.29
    got=fraction(g,b,c,q,cap,tol)
    expected=np.array([reference(*z,cap,tol) for z in zip(g,b,c,q)])
    diff=np.abs(got-expected).max()
    middle=int(((got>1.e-5)&(got<.99999)).sum())
    print(n,'LPs,',middle,'fractional, worst error',diff)
    assert diff<1.e-7 and middle>20
    # No uncertainty, both coordinates exactly on the same control axis.
    z=np.array([[1.,1.]])
    a=fraction(z[...,None],np.zeros_like(z),np.array([[1.,-1.]]),.1*z)
    assert np.allclose(a,[.19])

if __name__=='__main__':main()
