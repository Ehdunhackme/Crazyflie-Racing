"""Command-level attitude priority using the model. No change to the servo."""
import torch
from pilot import physics

@torch.no_grad()
def reserve(s,a,lib,threshold=.45):
    # The norm of the quaternion's roll and pitch components is the sine of
    # half the tilt angle. The evaluator terminates above .60.
    b=physics(s,a,lib)
    at_risk=(b[:,4:6].square().sum(1)>threshold**2)
    if not at_risk.any():return a
    state=s[at_risk]
    u=a[at_risk]
    # Ask for less climb before reducing the horizontal request. The last
    # candidate requests a level attitude in case none of the others suffice.
    amounts=u.new_tensor([1.,.55,.40,.25,.12,0.,-.20,-.25,-.30])
    scale=u.new_tensor([1.,1.,1.,1.,1.,1.,1.,.55,0.])
    options=u[:,None,:].expand(-1,len(amounts),-1).clone()
    options[:,:,2]=torch.minimum(options[:,:,2],amounts)
    options[:,:,:2]*=scale[None,:,None]
    future=physics(state.repeat_interleave(len(amounts),0),options.flatten(0,1),lib)
    reach=future[:,4:6].norm(dim=1).view(len(state),-1)
    # Among feasible choices use the smallest intervention in the given order.
    # Otherwise choose the lowest predicted tilt.
    feasible=(reach<=threshold)
    k=torch.where(feasible.any(1),feasible.long().argmax(1),reach.argmin(1))
    out=a.clone()
    out[at_risk]=options[torch.arange(len(state)),k]
    return out.contiguous()

class Caution:
    """Empirical error by prefix length and open-loop horizon, not a posterior."""
    def __init__(self,strength=.52,threshold=.3,second=.72,record=False):
        import numpy as np
        raw=np.loadtxt('confidence.csv',delimiter=',',skiprows=1)
        self.table=torch.from_numpy(raw[:,6].reshape(5,16,31).mean(0).astype('float32'))
        self.strength,self.threshold,self.second=strength,threshold,second
        self.record=[] if record else None
    def __call__(self,s,g,a,k,counts):
        n=counts.gather(1,torch.stack((k,k+1),1))
        speed=s[:,7:8]
        eta=(g[:,:,0]-s[:,:1]).clamp(min=0.)/speed.clamp(min=2.9)
        horizon=((g[:,:,-1]+eta)*10).round().long().clamp(0,30)
        envelope=self.table[(n-1).clamp(0,15),horizon]
        age=torch.where(n>0,g[:,:,-1],torch.ones_like(envelope))
        stale=((age-.25)*2.5).clamp(0.,1.)
        risk=((envelope-self.threshold)/.28).clamp(0.,1.)
        # A gate beyond the visible range is normal. Demand evidence of stale
        # *current* observations before responding to a missing second gate.
        risk=torch.where(n==0,torch.ones_like(risk),risk)*stale
        amount=torch.maximum(risk[:,0],risk[:,1]*stale[:,0]*self.second*(k<7))
        amount*=((speed[:,0]-2.60)*.8).clamp(0.,1.)
        out=a.clone()
        out[:,0]=torch.minimum(a[:,0],(a[:,0]-self.strength*amount).clamp_min(-.32))
        if self.record is not None:
            self.record.append(torch.cat((k[:,None],n,g[:,:,-1],speed,envelope,amount[:,None],(a-out)[:,:1]),1).numpy())
        return out
