"""Jacobian of the finish time and the first two moving-plane errors."""
import numpy as np
import torch
from branches.tangent import linearize
from bounded.box import solve

def sensitivity(lib,states,actions,t,interval,slope,last,forward_step):
    """Return [-d(error), -d(finish time)]/d(commands) in one reverse pass.

    The crossing step, last index, predicted gate motion and innovation
    are held fixed. The fraction inside the step is differentiated.
    """
    n,h,_=actions.shape
    row=torch.arange(n)
    end=interval[row,last]
    assert (end>=0).all() and (forward_step>.15).all()
    use=torch.arange(h)[None,:]<=end[:,None]
    jac=linearize(lib,states[use],actions[use])
    rhs=states.new_zeros(n,h+1,3,5)
    lane,plane=torch.where(interval>=0)
    step=interval[lane,plane]
    alpha=(10.*t[lane,plane]-step).clamp(0.,1.)
    for j,b in ((step,1.-alpha),(step+1,alpha)):
        for axis in (0,1):
            rhs[lane,j,axis+1,plane*2+axis]=b
            rhs[lane,j,0,plane*2+axis]=b*slope[lane,plane,axis]
    w=(10.*t[row,last]-end).clamp(0.,1.)
    rhs[row,end,0,4]=(1.-w)*.1/forward_step
    rhs[row,end+1,0,4]=w*.1/forward_step
    index=use.long().flatten().cumsum(0).reshape_as(use)-1
    du=states.new_zeros(n,h,3,5)
    adj=states.new_zeros(n,17,5)
    for j in range(h-1,-1,-1):
        lanes=use[:,j]
        if not lanes.any():continue
        adj[:,:3]+=rhs[:,j+1]
        value=torch.bmm(jac[index[lanes,j]],adj[lanes])
        du[lanes,j]=value[:,17:]
        adj[lanes]=value[:,:17]
    return du.flatten(1,2).transpose(1,2).double().contiguous().numpy()

def update(J,u,errors,benefit,step=.34,penalty=.035):
    """Linear time objective, local regularization and bounded controls."""
    nominal=u.flatten(1).double().numpy()
    e=errors.flatten(1).double().numpy()
    diag=np.full_like(e,penalty)
    # The fourth dimension of J's row index is the last vertical error.
    # The fifth is seconds saved per unit change in command.
    ref=benefit[:,None]*J[:,4]
    lo=np.maximum(-step,-1.-nominal)
    hi=np.minimum(step,1.-nominal)
    d=solve(J[:,:4],e,diag,ref,lo,hi)
    q=torch.tensor(nominal+d,dtype=u.dtype).view_as(u)
    assert (q.abs()<=1.00001).all()
    return q
