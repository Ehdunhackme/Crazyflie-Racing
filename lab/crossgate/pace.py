"""Extra progress reference while two estimated crossings remain in reach."""
from dataclasses import replace
import numpy as np
from refine import step_response

def fraction(g,b,c,q,cap=.84,tol=.29):
    """Largest alpha in [0,1] reachable continuously from 0. One axis."""
    m,_,h=g.shape
    normals=np.empty((m,h+2,2))
    normals[:,:2]=np.eye(2)
    normals[:,2:,0]=g[:,1]
    normals[:,2:,1]=-g[:,0]
    norm=np.abs(normals).sum(2,keepdims=True)
    normals/=np.where(norm>0,norm,1.)
    slack=cap*np.abs(normals@g).sum(2)+np.einsum('nij,nj->ni',np.abs(normals),tol-q)
    origin=np.einsum('nij,nj->ni',normals,b)
    change=np.einsum('nij,nj->ni',normals,c)
    ok=(slack+1.e-10>=np.abs(origin)).all(1)
    # |origin - alpha * change| <= slack. Bound for the decreasing
    # halfspace facing positive alpha. A zero row imposes no restriction.
    rhs=slack+origin*np.sign(change)
    limit=np.divide(rhs,np.abs(change),where=np.abs(change)>1.e-12,out=np.ones_like(rhs))
    return np.where(ok,np.clip(limit.min(1),0.,1.),0.)

def permit(tape,live):
    times=tape.t.numpy()[live]
    h=tape.u.shape[1]
    rem=times[:,:,None,None]-.1*np.arange(h+1)[None,None,:,None]
    resp=step_response(rem,np.array([.115,.024]),.18)[0]
    g=6.*(resp[:,:,:-1]-resp[:,:,1:])
    u=tape.u.numpy()[live]
    pulse=np.minimum(.24*np.exp(-.54*np.arange(h)),np.maximum(0.,1.-u[:,:,0]))
    dx=np.einsum('nij,nj->ni',g[:,:,:,0],pulse)
    c=dx[:,:,None]*tape.slope.numpy()[live]
    b=tape.err.numpy()[live]+np.einsum('nijk,njk->nik',g,u[:,:,1:])
    q=tape.spread.numpy()[live]
    m=len(times)
    z=fraction(g.transpose(0,3,1,2).reshape(m*2,2,h),
        b.transpose(0,2,1).reshape(m*2,2),
        c.transpose(0,2,1).reshape(m*2,2),np.repeat(q,2,axis=0))
    return z.reshape(m,2).min(1)

def faster(cfg,tape,passed,name):
    assert name in ('fixed','reserve','mild')
    early=(passed.numpy()<6)
    live=early&(tape.seen.numpy()>.5).all(1)&(tape.t.numpy()>0.).all(1)
    z=np.zeros(len(live))
    if live.any():
        z[live]=1. if name=='fixed' else permit(tape,live)
    if name=='mild':z*=.52
    return replace(cfg,boost=cfg.boost+.28*z,speed=cfg.speed+.85*z)
