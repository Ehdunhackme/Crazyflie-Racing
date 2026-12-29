"""Depth consistency with the preceding gate. No true layout at inference."""
import torch

def geometry(g,h,k,s,counts,blend=0.):
    rows=torch.arange(len(k))
    # Use the previous plane when it is well observed and nearby. This check
    # only constrains stale estimates that fall clearly outside training support.
    out=g.clone()
    for j in range(2):
        ix=(k+j-1).clamp(0,7)
        prev=h[rows,ix,0]
        active=(k+j>0)&(k+j<8)&(counts[rows,ix]>=6)&((prev-s[:,0]).abs()<4.5)
        active&=(g[:,j,-2]>.5)&(g[:,j,-1]>.24)
        d=g[:,j,0]-prev
        distance=d.clamp(3.1,4.2)
        take=active&((d-distance).abs()>.12)
        out[:,j,0]=torch.where(take,prev+(1-blend)*distance+blend*3.65,g[:,j,0])
    return out

class Lookahead:
    """Leave more time to turn if a nominal rollout already predicts a large miss."""
    def __init__(self,gain=.50,cutoff=.28):
        self.gain=gain;self.cutoff=cutoff
    def __call__(self,s,action,t,e,g):
        tau=torch.from_numpy(t)
        error=torch.from_numpy(e).norm(dim=-1)
        # Braking too late increases transverse demand. Fade below 0.5 s.
        window=((tau-.22)/.28).clamp(0.,1.)
        severity=((error-self.cutoff)/.22).clamp(0.,1.)
        val=(severity*window).amax(1)*((s[:,7]-2.55)*.8).clamp(0.,1.)
        u=action.clone()
        u[:,0]=torch.minimum(u[:,0],(u[:,0]-self.gain*val).clamp_min(-.45))
        return u
class Vertical:
    # Upward acceleration is limited by total thrust, especially at high tilt.
    def __init__(self,threshold=.32):
        self.threshold=threshold
    def __call__(self,s,action,t,e,g):
        tau=torch.from_numpy(t)
        up=torch.from_numpy(e[:,:,1])
        risk=((up-self.threshold)/.15).clamp(0.,1.)*((tau-.35)/.25).clamp(0.,1.)
        v=risk.amax(1)*((s[:,7]-2.55)*.8).clamp(0.,1.)
        u=action.clone()
        u[:,0]=torch.minimum(u[:,0],(u[:,0]-.55*v).clamp_min(-.45))
        return u

def estimate():
    events,y,n,course,held=torch.load('observations.pt',weights_only=True,mmap=True)
    d=y[:,0].diff()[(course[1:]==course[:-1])&(~held[1:])]
    print(len(d),'training pairs, min median max:',d.min().item(),d.median().item(),d.max().item())
    assert int(d.min()*10)/10==3.1 and (int(d.max()*10)+1)/10==4.2
if __name__=='__main__':estimate()
