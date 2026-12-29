"""Validate the support test against box-constrained minimax linear programs."""
from itertools import product
import numpy as np
from scipy.optimize import linprog
from .reserve import tolerance

def lp(G,u,e,q,k,cap):
    h=len(u)
    # Written in terms of all commands, not just the free suffix.
    cost=np.zeros(h+1)
    cost[-1]=1.
    lhs=np.c_[np.vstack((G,-G)),-np.ones(4)]
    bounds=[(float(a),float(a)) for a in u[:k]]+[(-cap,cap)]*(h-k)+[(0.,None)]
    results=[]
    for change in product((-1.,1.),repeat=2):
        target=e+G@u+q*change
        sol=linprog(cost,A_ub=lhs,b_ub=np.r_[target,-target],bounds=bounds,method='highs')
        assert sol.success
        results.append(sol.fun)
    return max(results)

def main():
    n=36
    h=9
    rng=np.random.default_rng(8893534)
    G=rng.normal(0,.23,size=(n,2,h))
    G[:7,1]=.6*G[:7,0]
    G[7:11]=0.
    G[11:16,0,3:]=0.
    u=rng.uniform(-1.,1.,size=(n,h))
    e=rng.normal(0,.32,size=(n,2))
    q=rng.uniform(0,.52,size=(n,2))
    q[16:19]=0.
    vals=[]
    for k in (0,1,4,8,h):
        actual=tolerance(G,u,e,q,k)
        expected=np.array([lp(*x,k,1.) for x in zip(G,u,e,q,strict=True)])
        vals.append(actual)
        err=np.abs(expected-actual).max()
        print(f'Prefix {k} of {h}, {n*4} linear programs, max discrepancy {err:.3g}')
        assert err<1.e-7
    # With all nominal actions in bounds, each delay removes options.
    assert np.diff(vals,axis=0).min()>-1.e-12
    assert np.allclose(vals[-1],(np.abs(e)+q).max(1))

if __name__=='__main__':main()
