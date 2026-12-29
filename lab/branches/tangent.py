"""Differentiate two interpolated plane errors along the nominal controls."""
import numpy as np
import torch
from pilot import C

def linearize(lib,x,a):
    """Return transposed one-step Jacobians, including servo and rotor lag."""
    z=torch.cat((x,a),dim=-1).reshape(-1,20).contiguous()
    assert z.dtype==torch.float32
    jac=z.new_empty((len(z),20,17))
    y=z.new_empty((len(z),17))
    lib.dynamics(len(z),*[C.c_void_p(u.data_ptr()) for u in (z,y,jac)])
    return jac

def event_matrix(lib,x,a,t,idx,slope):
    """Map an independent perturbation of the control tape to -delta error.

    idx is the first tick of the interval containing each crossing, or -1.
    The gate trajectories and innovation are fixed. A crossing between
    j and j+1 depends on the positions at *both* ends of that interval.
    """
    n,h,_=a.shape
    use=torch.arange(h)[None,:]<=idx.amax(1)[:,None]
    out=x.new_zeros(n,h,3,4)
    if not use.any():return out.flatten(1,2).transpose(1,2).numpy()
    derivative=linearize(lib,x[use],a[use])
    # Endpoint covectors of the interpolated gate-plane residuals.
    cuts=x.new_zeros(n,h+1,3,4)
    lane,gate=torch.where(idx>=0)
    j=idx[lane,gate]
    frac=(t[lane,gate]*10.-j).clamp(0.,1.)
    for k,weight in ((j,1.-frac),(j+1,frac)):
        for axis in (0,1):
            cuts[lane,k,axis+1,2*gate+axis]=weight
            cuts[lane,k,0,2*gate+axis]=weight*slope[lane,gate,axis]
    # Pull all four coordinates back together, only where control can still
    # change an upcoming event. Derivatives after the last crossing are zero.
    ids=torch.cumsum(use.long().flatten(),0).reshape_as(use)-1
    adj=x.new_zeros(n,17,4)
    for k in range(h-1,-1,-1):
        ix=use[:,k]
        if not ix.any():continue
        adj[:,:3]+=cuts[:,k+1]
        grad=torch.bmm(derivative[ids[ix,k]],adj[ix])
        out[ix,k]=grad[:,17:]
        adj[ix]=grad[:,:17]
    return out.flatten(1,2).transpose(1,2).contiguous().numpy()

def replace_matrix(nominal,lib,tape,which,forward):
    if not which.any():return nominal
    q=torch.from_numpy(which)
    full=event_matrix(lib,tape.states[q],tape.u[q],tape.t[q],tape.interval[q],tape.slope[q])
    full[:,:,::3]*=forward
    nominal[which]=full
    return nominal
