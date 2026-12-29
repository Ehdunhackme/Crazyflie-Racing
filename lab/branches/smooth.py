"""Same one-step state and command cost in the two inner loops."""
import torch
import torch.nn.functional as F

def segment(s,g,a,prev,y,gp,drive):
    before=g[:,0,:3]-s[:,:3]
    after=gp[:,0,:3]-y[:,:3]
    visible=(g[:,0,-2]>.5)&(before[:,0]>0)
    cross=(after[:,0]<=0)&visible
    alpha=(before[:,0]/(before[:,0]-after[:,0]).clamp_min(.01)).clamp(0.,1.)
    e=before[:,1:]+alpha[:,None]*(after[:,1:]-before[:,1:])
    offset=e.norm(dim=1)
    # Weak centering gradient when the finite window just misses a
    # crossing, strong centering near the interpolated gate plane.
    band=torch.exp(-5.*after[:,0].square())
    align=.48*band*F.smooth_l1_loss(after[:,1:],torch.zeros_like(e),reduction='none',beta=.32).sum(1)
    align=align+cross.float()*(6.*offset.square()+1.3*F.softplus(15.*(offset-.36)))
    # Drop the speed incentive on stale or missing tracks.
    freshness=(1.-(g[:,0,-1]-.2).clamp(0.,.9)).detach()
    speed=y[:,7]
    over=F.softplus(6.*(speed-4.95))/6.
    cost=(visible.float()*(align-drive*speed*freshness)
          +.5*over.square()+.016*(a-prev).square().sum(1)
          +.01*y[:,10:13].square().sum(1)
          +.26*F.softplus(22*(y[:,4:6].norm(dim=1)-.38)))
    return cost,cross
