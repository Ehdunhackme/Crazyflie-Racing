"""Two independent optimizers and a check against explicit pulse rollouts."""
from types import SimpleNamespace
import math
import torch
import numpy as np
from scipy.optimize import linprog
from itertools import product

def corner_bound(B,offset,allowance,cap):
    n=B.shape[-1]
    M=np.c_[np.vstack([B,-B]),-np.ones(4)]
    results=[]
    for sign in product((-1.,1.),repeat=2):
        center=offset+np.asarray(sign)*allowance
        sol=linprog(np.r_[np.zeros(n),1.],A_ub=M,b_ub=np.r_[center,-center],
            bounds=[(-cap,cap)]*n+[(0,None)],method='highs',options={
                'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})
        assert sol.success and (M@sol.x-np.r_[center,-center]).max()<1.e-8
        results.append(sol.fun)
    return max(results)

from .filter import Filter,bounds,minimize,excess,components,change,response

def oracle(a,b,ref,lam):
    # On each segment of the upper hull the squared cost is quadratic.
    # Deliberately include all intersections, even ones not on that hull.
    i,j=np.triu_indices(len(a),1)
    ok=b[i]!=b[j]
    i,j=i[ok],j[ok]
    cross=(a[j]-a[i])/(b[i]-b[j])
    mid=(lam*ref-a*b)/(lam+b*b)
    x=np.clip(np.r_[-1.,1.,cross,mid],-1.,1.)
    score=(a[:,None]+b[:,None]*x).max(0)**2+lam*(x-ref)**2
    return x[np.argmin(score)]

def exact():
    rng=np.random.default_rng(89188)
    worst=0.
    intersection=0.
    lp_count=0
    n=44
    for h in (0,1,2,6,13,16):
        for cap in (.0,.92):
            spec=Filter(cap=cap)
            B=rng.normal(0.,.15,(n,2,h))
            B[1:5,0]=.52*B[1:5,1]
            B[5:8]=0.
            B[8:12,0]=0.
            b=rng.normal(0.,.7,(n,2))
            g=rng.normal(0.,.30,(n,2))
            g[12:17]=0.
            q=rng.uniform(0.,.65,(n,2))
            q[:3]=0.
            f=rng.uniform(-1.,1.,n)
            a,s=bounds(b,g,B,q,spec)
            y=minimize((a,s),f,spec.penalty)
            for i in range(n):
                answer=oracle(a[i],s[i],f[i],spec.penalty)
                intersection=max(intersection,abs(y[i]-answer))
            assert intersection<1.0001/2**20
            now=excess((a,s),y)
            for i in (0,2,6,10,11,14,18,24,34,42):
                # Minimize independently for all four transverse error corners.
                val=corner_bound(B[i],b[i]-g[i]*y[i],q[i],cap)
                worst=max(worst,abs(max(0.,val-spec.radius)-now[i]))
                lp_count+=4
            assert worst<3.e-8
    print(n*12,'envelope problems max command discrepancy',intersection)
    print(lp_count,'linear programs max excess discrepancy',worst)

def check_components():
    torch.manual_seed(6581)
    n,H=24,17
    tape=SimpleNamespace(t=torch.rand(n,2)*1.7,u=torch.rand(n,H,3)*2.-1.,
        slope=torch.randn(n,2,2)*.6,err=torch.randn(n,2,2)*.3,spread=torch.rand(n,2)*.54)
    tape.t[:5,1]=0.
    tape.err[:5,1]=0.
    ref=torch.rand(n,3)*2.-1.
    penalty=[]
    total=0
    for delay in (1,4,17):
        spec=Filter(lag=delay)
        result,active,lines,old=change(tape,ref,spec)
        total+=active.sum()
        r=excess(lines,result[:,1:].reshape(-1))
        penalized=r*r+spec.penalty*(result[:,1:].reshape(-1)-ref[:,1:].numpy().reshape(-1))**2
        assert (penalized<=old**2+1.e-12).all()
        assert np.array_equal(result[:,0],ref[:,0].numpy())
        b,g,B,q=components(tape,result[:,0],spec)
        y=np.random.default_rng(8230).uniform(-.8,.8,(n,H-delay,2))
        # Iterate commands explicitly with the closed-form step response.
        for i in range(n):
            for p in range(2):
                for j in range(2):
                    z=tape.err[i,p,j].item()
                    t=float(tape.t[i,p])
                    for k in range(H):
                        for axis in (0,j+1):
                            alt=(result[i,axis] if k==0 else y[i,k-delay,j] if k>=delay and axis else float(tape.u[i,k,axis]))
                            factor=float(tape.slope[i,p,j]) if not axis else 1.
                            delta=float(tape.u[i,k,axis])-alt
                            def pos(s):
                                a=max(0.,s)
                                drag=.18
                                lag=.024 if axis==2 else .115
                                x=(1.-math.exp(-drag*a))/drag
                                z0=(1.-math.exp(-a/lag))*lag
                                return (a-x)/drag-(x-z0)/(1./lag-drag)
                            z+=factor*delta*6.*(pos(t-.1*k)-pos(t-.1*(k+1)))
                    slot=i*2+j
                    calc=b[slot,p]-g[slot,p]*result[i,j+1]-B[slot,p]@y[i,:,j]
                    penalty.append(abs(z-calc))
    assert max(penalty)<1.e-9 and total>0
    print('command histories',len(penalty),'worst agreement error',max(penalty))

if __name__=='__main__':
    torch.set_num_threads(1)
    exact()
    check_components()
