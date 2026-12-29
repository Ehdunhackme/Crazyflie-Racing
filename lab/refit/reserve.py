"""Minimum simultaneous steering error when the recovery starts k actions late."""
import numpy as np

def tolerance(G,u,e,q,k,cap=1.):
    """One transverse dimension and two gate planes. Bounds in normalized commands."""
    m,dim,h=G.shape
    assert dim==2 and u.shape==(m,h) and e.shape==q.shape==(m,dim)
    assert 0<=k<=h and cap>=0
    B=G[:,:,k:]
    target=e+np.einsum('mij,mj->mi',B,u[:,k:])
    if k==h or not cap:return (np.abs(target)+q).max(1)
    cost=np.abs(target)+q-cap*np.abs(B).sum(2)
    normals=B[:,::-1].transpose(0,2,1).copy()
    normals[:,:,1]*=-1.
    norms=np.abs(normals).sum(2,keepdims=True)
    normals/=np.where(norms>0,norms,1.)
    projection=np.abs(np.einsum('mhi,mi->mh',normals,target))
    budget=np.einsum('mhi,mi->mh',np.abs(normals),q)
    cost2=projection+budget-cap*np.abs(normals@B).sum(2)
    return np.maximum(np.maximum(cost.max(1),cost2.max(1)),0.)

def required(tape,k,scale=1.,cap=1.):
    """Most demanding transverse coordinate in the nominal preview."""
    from mpc import step_response
    m,h,_=tape.u.shape
    t=tape.t.numpy()
    dt=t[:,:,None,None]-.1*np.arange(h+1)[None,None,:,None]
    r=step_response(dt,np.array([.115,.024]),.18)[0]
    G=6.*(r[:,:,:-1]-r[:,:,1:])
    G=G.transpose(0,3,1,2).reshape(2*m,2,h)
    u=tape.u[:,:,1:].numpy().transpose(0,2,1).reshape(2*m,h)
    e=tape.err.numpy().transpose(0,2,1).reshape(2*m,2)
    q=np.repeat(scale*tape.spread.numpy()*(t>0),2,axis=0)
    return tolerance(G,u,e,q,k,cap).reshape(m,2).max(1)
