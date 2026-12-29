"""Compare all corners against a time-domain response and independent linear programs."""
from types import SimpleNamespace
from itertools import product
import math
import numpy as np
import torch
from tempo.command import SIZE
from .rule import allowance,blocked,LAG,CAP,MAX_ERROR

def independent(t,h,lag):
    from scipy.linalg import expm
    # Unit held command, normalized acceleration 6 m/s². Integrate with
    # an augmented transition matrix instead of the scalar step formula.
    dyn=np.array([[0.,1.,0.,0.],[0.,-.18,1.,0.],[0.,0.,-1/lag,6./lag],[0.,0.,0.,0.]])
    def at(dt):
        return 0. if dt<=0. else float(expm(dyn*dt)[0,3])
    return -np.diff([at(t-.1*j) for j in range(h+1)])

def lp(B,b):
    from scipy.optimize import linprog
    U=np.vstack([B,-B])
    obj=np.r_[np.zeros(B.shape[1]),1.]
    res=linprog(obj,np.column_stack([U,-np.ones(len(U))]),np.r_[b,-b],
                bounds=[(-CAP,CAP)]*B.shape[1]+[(0.,None)],method='highs',
                options=dict(dual_feasibility_tolerance=1.e-10,primal_feasibility_tolerance=1.e-10))
    assert res.success
    return res.fun

def check():
    torch.set_num_threads(1)
    rng=np.random.default_rng(127662774)
    m=48
    h=17
    t=np.sort(rng.uniform(.02,1.7,(m,2)),axis=1)
    t[:7,1]=0.
    t[7:14]=0.
    t[14:22,1]=t[14:22,0]
    t[22:30]*=.2
    u=rng.uniform(-1.,1.,size=(m,h,3))
    u[::5,1,0]=1.
    a=rng.uniform(-1.,1.,size=(m,3))
    e=rng.normal(0.,.27,(m,2,2))*(t>0)[:,:,None]
    s=rng.uniform(-1.,1.,size=(m,2,2))
    q=rng.uniform(0.,.55,size=(m,2))
    tape=SimpleNamespace(**{k:torch.as_tensor(v) for k,v in
        {'t':t,'u':u,'err':e,'slope':s,'spread':q}.items()})
    amount=torch.full((m,),SIZE,dtype=torch.double)
    amount[::4]=0.
    amount[1::4]=-SIZE
    cases=0
    largest=0.
    for remaining in (True,False):
        result=allowance(tape,torch.as_tensor(a),remaining)
        mask=blocked(tape,torch.as_tensor(a),amount,remaining)
        for lane in range(m):
            gx=np.array([independent(T,h,.115) for T in t[lane]])
            row=[]
            for axis,lag in enumerate([.115,.024]):
                gy=np.array([independent(T,h,lag) for T in t[lane]])
                worst=-1.
                positive=min(SIZE,1.-u[lane,1,0])
                ds=[0.,positive,.37*positive] if remaining else [0.]
                corners=[]
                for change in ds:
                    inc=gx[:,0]*(a[lane,0]-u[lane,0,0])+gx[:,1]*change
                    err=e[lane,:,axis]-s[lane,:,axis]*inc
                    # Original transverse path through the common prefix.
                    rest=u[lane,:,1+axis].copy()
                    rest[0]-=a[lane,1+axis]
                    rest[1:LAG]=0.
                    target=err+gy@rest
                    vs=[]
                    for signs in product([-1.,1.],repeat=2):
                        offset=signs*q[lane]*(t[lane]>0.)
                        vs.append(lp(gy[:,LAG:],target+offset))
                        cases+=1
                    corners.append(max(vs))
                if remaining:assert corners[-1]<=max(corners[:2])+2.e-8
                row.append(max(corners))
                largest=max(largest,abs(row[-1]-result[lane,axis]))
            assert bool(mask[lane])==bool(amount[lane]>0. and (t[lane,0]<=0. or max(row)>MAX_ERROR))
    print(cases,'linear programs, largest difference',largest)
    assert largest<3.e-8

if __name__=='__main__':check()
