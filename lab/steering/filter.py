"""A single-step command adjustment with a delayed recourse model."""
from dataclasses import dataclass
import numpy as np
from mpc import step_response

@dataclass(frozen=True)
class Filter:
    lag:int=4
    cap:float=.92
    radius:float=.36
    penalty:float=.008
    scale:float=1.

def faces(B):
    count,_,n=B.shape
    # Include coordinate axes even for zero rank or one remaining step.
    a=np.zeros((count,n+2,2))
    a[:,0,0]=1.
    a[:,1,1]=1.
    a[:,2:,0]= B[:,1]
    a[:,2:,1]=-B[:,0]
    length=np.abs(a).sum(2,keepdims=True)
    return a/np.where(length>1.e-14,length,1.)

def bounds(b,g,B,q,rule):
    """Affine pieces of the minimum extra error given a first command."""
    normals=faces(B)
    value=np.einsum('mhi,mi->mh',normals,b)
    budget=np.einsum('mhi,mi->mh',np.abs(normals),q)
    support=rule.cap*np.abs(normals@B).sum(2)
    intercept=budget-support-rule.radius
    slope=-np.einsum('mhi,mi->mh',normals,g)
    zero=np.zeros_like(slope[:,:1])
    return np.hstack([zero,intercept+value,intercept-value]),np.hstack([zero,slope,-slope])

def excess(lines,x):
    a,b=lines
    return (a+b*x[:,None]).max(1)

def minimize(lines,reference,penalty,ticks=20):
    """Return the unique minimizer over the command box, to bisection tolerance."""
    assert penalty>0 and np.isfinite(penalty)
    x=reference.clip(-1.,1.).astype(float)
    active=excess(lines,x)>0
    if not active.any():return x
    a,b=(x0[active] for x0 in lines)
    t=reference[active]
    j=np.arange(len(t))
    lo=-np.ones_like(t,dtype=float)
    hi=-lo
    for _ in range(ticks):
        mid=.5*(lo+hi)
        all_lines=a+b*mid[:,None]
        idx=all_lines.argmax(1)
        # Any active subgradient gives a valid bracket for a convex function.
        slope=b[j,idx]*all_lines[j,idx]+penalty*(mid-t)
        lo=np.where(slope<0.,mid,lo)
        hi=np.where(slope>=0.,mid,hi)
    x[active]=.5*(lo+hi)
    return x

def response(t,H):
    grid=t[:,:,None,None]-.1*np.arange(H+1)[None,None,:,None]
    d=step_response(grid,np.array([.115,.024]),.18)[0]
    return 6.*(d[:,:,:-1]-d[:,:,1:])

def components(tape,f,rule):
    """Stack the horizontal and vertical two-gate subproblems per trajectory."""
    u=tape.u.numpy()
    t=tape.t.numpy()
    m,H,_=u.shape
    k=rule.lag
    assert 1<=k<=H and 0<=rule.cap<=1. and rule.scale>=0. and rule.radius>=0.
    G=response(t,H)
    timing=tape.slope.numpy()*G[:,:,0,:1]
    base=tape.err.numpy()+timing*(u[:,0,0]-f)[:,None,None]
    target=base.transpose(0,2,1).reshape(2*m,2)
    cmd=u[:,:,1:].transpose(0,2,1).reshape(2*m,H)
    proj=G.transpose(0,3,1,2).reshape(2*m,2,H)
    g=proj[:,:,0]
    B=proj[:,:,k:]
    b=target+g*cmd[:,:1]+np.einsum('mih,mh->mi',B,cmd[:,k:])
    q=np.repeat((t>0)*rule.scale*tape.spread.numpy(),2,axis=0)
    return b,g,B,q

def change(tape,request,rule):
    """Check the ACTUAL proposed first command; rollout stays unmodified."""
    x=request.numpy().astype(float)
    args=components(tape,x[:,0],rule)
    lines=bounds(*args,rule)
    ref=x[:,1:].reshape(-1)
    z=minimize(lines,ref,rule.penalty)
    before=excess(lines,ref)
    after=excess(lines,z)
    ok=(before>0)&(after*after+rule.penalty*(z-ref)**2<before*before-1.e-10)
    adj=np.where(ok,z,ref)
    result=x.copy()
    result[:,1:]=adj.reshape(-1,2)
    active=np.abs(result-x).max(1)>1.e-5
    return result,active,lines,before

def costs(tape,request,updated,rule,lines,before):
    """Reject if actuator projection reverses the improvement."""
    a=request.numpy().astype(float)
    z=updated.numpy().astype(float)
    if np.any(a[:,0]!=z[:,0]):
        lines=bounds(*components(tape,z[:,0],rule),rule)
    after=excess(lines,z[:,1:].reshape(-1))
    old=(before**2).reshape(-1,2).sum(1)
    new=(after**2).reshape(-1,2).sum(1)+rule.penalty*((z-a)**2).sum(1)
    return old,new
