"""A residual oscillator decoder. No future labels or simulator handle."""
import torch
from torch import nn
from . import scale as radii

def describe(g,n):
    """Phase invariants of an elliptical oscillator in the gate plane."""
    w=g[...,7].clamp_min(.1)
    speeds=torch.hypot(g[...,3:5],g[...,5:7]*w.unsqueeze(-1))
    return torch.stack([speeds[...,0],w,speeds[...,0]/w,speeds[...,1]/w,
                        n.float().clamp(0.,28.)],-1)

def scale(z):
    offset=z.new_tensor([1.3,3.,.42,.26,14.])
    unit=z.new_tensor([.60,1.5,.10,.07,10.])
    return ((z-offset)/unit).clamp(-5.,5.)

def advance(g,dt):
    """Allow negative dt for time-aligned labels. dt ends in a singleton."""
    p,v,c,w=g.split((3,2,2,1),-1)
    phase=dt*w
    a,b=phase.cos(),phase.sin()
    c1=c*a+(v/w.clamp_min(.1))*b
    v1=v*a-w*c*b
    single=c1[...,:1]
    return torch.cat([p[...,:1].expand_as(single),p[...,1:]+c1-c,v1,c1,w.expand_as(single)],-1)

def neighbors(descriptors,rows,columns):
    # All groups contain eight slots. The target is explicitly dropped.
    index=torch.arange(7).expand(len(rows),7)
    other=index+(index>=columns.unsqueeze(1)).long()
    return descriptors[rows[:,None],other]

class CourseReadout(nn.Module):
    """Infer per-gate oscillator corrections from the other visible tracks."""
    def __init__(self,range_fit=False):
        super().__init__()
        self.range_fit=range_fit
        extra=radii.DIM if range_fit else 0
        self.pool=nn.Sequential(nn.Linear(5,32),nn.SiLU(),nn.Linear(32,24),
                                nn.SiLU(),nn.Linear(24,2))
        self.delta=nn.Sequential(nn.Linear(320+5+4+3+2+8+extra,160),nn.SiLU(),nn.Linear(160,128),
                                 nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,8))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('step',torch.tensor([.63,.20,.20,.90,.70,.28,.20,1.65]))

    def context(self,support,target):
        valid=support[...,4]>=5
        # A frame with two sightings must be equivalent to no observation.
        support=torch.where(valid[...,None],support,0.)
        dz,logw=self.pool(scale(support)).unbind(-1)
        local=support[...,0]+.32*dz.tanh()
        weight=valid.float()*((support[...,4]-3.)/11.).clamp(0.,1.).square()
        weight=weight*(1.2*logw.tanh()).exp()
        total=weight.sum(1)
        def mean(x):return (weight*x).sum(1)/total.clamp_min(1.e-8)
        mu=mean(local)
        spread=(mean((local-mu[:,None]).square())+1.e-6).sqrt()
        count=valid.float().sum(1)
        speed=target[:,0]
        diff=mu-speed
        context=torch.stack([(mu-1.3)/.6,spread*7.,total.log1p(),
            count*.25,diff*2.,diff.abs()*2.,(mean(support[...,0])-1.3)/.6,
            (mean(support[...,1])-3.)/1.5],1).clamp(-5.,5.)
        return context*(count[:,None]>0)

    def forward(self,g,h,correction,n,support,optical=None):
        compact=describe(g,n)
        ctx=self.context(support,compact)
        z=torch.cat([3.*h,scale(compact),g[:,3:5],g[:,5:7]*3.,
                     correction*3.,n[:,None].float().clamp(1.,28.).log()*.5,
                     (n[:,None].float()+1.).reciprocal()*2.,ctx],1)
        if self.range_fit:
            assert optical is not None
            z=torch.cat([z,optical],1)
        step=self.step*self.delta(z.clamp(-6.,6.)).tanh()
        r=g+step
        return torch.cat([r[:,:7],r[:,7:].clamp(.65,7.)],1)

class Filter:
    """Use exactly one raw GRU history per track. Instantiate once per flight."""
    def __init__(self,gru,model,masked=False):
        self.gru=gru
        self.model=model
        self.masked=masked
        self.raw=None
        self.count=None
        self.geometry=None
    @torch.no_grad()
    def step(self,s,m=None):
        if m is None:
            # Predicted steps have no observations and cannot mutate memory.
            return self.gru.step(s)
        if self.raw is None:
            assert not s.any() and s.shape[1]==8
            self.raw=torch.zeros_like(s)
            self.count=torch.zeros(s.shape[:2],dtype=torch.long)
        x=self.gru.step(self.raw,m)
        self.raw=x
        seen=m[...,5]>.5
        self.count+=seen.long()
        row,col=torch.where(seen)
        state=self.gru.step(s)
        if not len(row):return state
        other=neighbors(describe(x,self.count),row,col)
        if self.masked:other.zero_()
        z=x[row,col]
        optical=None
        if self.model.range_fit:
            world=m[row,col,0]
            rel=m[row,col,6]
            if self.geometry is None:
                self.geometry=torch.zeros(*x.shape[:2],2,6,dtype=torch.double)
            self.geometry[row,col]+=radii.contribution(world,rel)
            optical=radii.summary(self.geometry[row,col],world,rel,z[:,0])
        proposal=self.model(z[:,:8],z[:,8:328],z[:,:3]-z[:,328:331],
                            self.count[row,col],other,optical)
        state[row,col]=torch.cat([proposal,z[:,8:]],1)
        return state
