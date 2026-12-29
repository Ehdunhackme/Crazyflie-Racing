"""A reserve test on the forward request, with shared actions for four ticks."""
import numpy as np
import torch
from refit.reserve import tolerance
from steering.filter import response
from tempo.command import WIDTH,SIZE

LAG=4
CAP=.92
MAX_ERROR=.36

def allowance(tape,proposal,second):
    """Minimum per-axis error allowance required by the changed plan.

    The estimate includes the timing derivative for the new command and
    uncertainty about the remaining tick of an acceleration request. The
    nominal action and the fully clipped increase bound that second change.
    """
    t=tape.t.numpy()
    u=tape.u.numpy()
    a=proposal.double().numpy()
    m,H,_=u.shape
    assert WIDTH==2 and H>=LAG and a.shape==(m,3)
    G=response(t,H)
    # Positive forward change advances the crossing. slope is the variation
    # of gate - drone position per metre flown on the nominal trajectory.
    shift=G[:,:,0,0]*(a[:,0]-u[:,0,0])[:,None]
    e=tape.err.double().numpy().copy()
    slope=tape.slope.numpy()
    e-=shift[:,:,None]*slope
    e-=G[:,:,0,:]*(a[:,None,1:]-u[:,:1,1:])
    if second:
        span=np.minimum(SIZE,np.maximum(0.,1.-u[:,1,0]))
        full=G[:,:,1,0]*span[:,None]
    else:full=np.zeros_like(shift)
    error=np.repeat(tape.spread.numpy()*(t>0),2,axis=0)
    B=G.transpose(0,3,1,2).reshape(m*2,2,H)
    cmd=u[:,:,1:].transpose(0,2,1).reshape(m*2,H)
    values=[]
    for target in [e,e-full[:,:,None]*slope] if second else [e]:
        dist=target.transpose(0,2,1).reshape(m*2,2)
        slack=tolerance(B,cmd,dist,error,LAG,CAP)
        values.append(slack.reshape(m,2))
    return np.maximum.reduce(values)

def blocked(tape,proposal,amount,second):
    active=amount>0.
    if not active.any():return active.clone()
    predicted=allowance(tape,proposal,second)
    # Kinematics cannot check a crossing that isn't in the horizon.
    # Only grant positive requests when at least the first one is in view.
    return active&((tape.t[:,0]<=0.)|torch.from_numpy(predicted.max(1)>MAX_ERROR))
