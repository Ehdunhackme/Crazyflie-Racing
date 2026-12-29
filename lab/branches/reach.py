"""Can the same lateral commands put us through *both* predicted centers?

Response matrix G maps a command to both crossings for one transverse axis.
The distance to the response zonotope is exact in the two-row approximation.
An independent LP checks the support calculation in test_reach.py.
"""
import numpy as np

def residual(g,target,cap=.88,coupled=True):
    # min ||target - G u||_inf with ||u||_inf <= cap.
    g=np.asarray(g,dtype=float)
    x=np.asarray(target,dtype=float)
    assert g.shape[:2]==x.shape and x.shape[1]==2 and cap>=0
    solo=np.maximum(0.,np.abs(x)-cap*np.abs(g).sum(axis=2)).max(axis=1)
    if not coupled:return solo
    # Edge normal to each nonzero column. The axes are already in solo.
    normals=g[:,::-1].transpose(0,2,1).copy()
    normals[:,:,1]*=-1.
    norm=np.abs(normals).sum(2,keepdims=True)
    normals/=np.where(norm>0,norm,1.)
    value=np.abs(np.einsum('mhi,mi->mh',normals,x))
    afford=cap*np.abs(normals@g).sum(2)
    return np.maximum(solo,(value-afford).max(1))

def reserve_error(response,e,actions,coupled):
    m,_,h,_=response.shape
    # Batch lateral and vertical separately. The vehicle simulator still
    # couples the axes. This forecast is an input to pace control only.
    g=response.transpose(0,3,1,2).reshape(2*m,2,h)
    u=actions[:,:,1:].transpose(0,2,1).reshape(2*m,h)
    target=e.transpose(0,2,1).reshape(2*m,2)+np.einsum('nij,nj->ni',g,u)
    d=residual(g,target,.88,coupled)
    return d.reshape(m,2).max(1)

def pressure(response,e,times,u,coupled):
    d=reserve_error(response,e,u,coupled)
    # Avoid a hard switch and let a nearly complete crossing finish. The
    # two-gate term can still act if only the first plane is imminent.
    support=np.clip((times.max(1)-.25)/.4,0.,1.)
    return support*np.clip((d-.065)/.205,0.,1.)
