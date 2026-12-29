"""Moving aperture observer. Only monocular fits and ego motion enter sight()."""
from fleet import *
from torch.nn import functional as F
H=int(os.getenv('FILTER_WIDTH','320'))
assert H in (96,320)
W=8+H+5
cat=lambda *x:torch.cat(x,-1)

def inputs(delta,vel,dt,relative,ego):
    # Longitudinal position is constant. Apparent changes in it reveal range bias.
    return cat(delta*10.,vel,dt*5.,relative[...,:1]*.2,relative[...,1:],ego[...,:3]/3.,ego[...,3:]*3.).clamp(-8,8)

class GateModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Same encoder/decoder for width controls.
        self.encoder=nn.Sequential(nn.Linear(14,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU())
        self.gru=nn.GRU(192,H,batch_first=True)
        self.head=nn.Sequential(nn.Linear(H,320),nn.SiLU(),nn.Linear(320,192),nn.SiLU(),nn.Linear(192,7))
    def decode(self,h,distance):
        r=self.head(h).tanh()
        # Use relative range to set the depth-correction scale.
        dx=r[...,:1]*(.15+.16*distance.abs())
        corr=cat(dx,.36*r[...,1:3])
        c=cat(.56*r[...,3:4],.36*r[...,4:5])
        w=3.7+3.*r[...,5:6]
        ratio=.67+.36*r[...,6:7]
        v=w*cat(c[...,1:2]/ratio,-c[...,:1]*ratio)
        return corr,v,c,w
    def step(self,s,m=None):
        shape=s.shape
        p,v,c,w,h,last,seen,age=s.reshape(-1,W).split([3,2,2,1,H,3,1,1],1)
        phase=.1*w
        cs=phase.cos();sn=phase.sin()
        cp=c*cs+v*sn/w.clamp_min(.1)
        vp=v*cs-w*c*sn
        pos=cat(p[:,:1],p[:,1:]+cp-c)
        out=cat(pos,vp,cp,w,h,last,seen,(age+.1)*seen)
        if m is not None:
            m=m.reshape(-1,14)
            active=m[:,5].bool()
            obs=m[active]
            dt=(age[active]+.1)*seen[active]
            delta=(obs[:,:3]-last[active])*seen[active]
            z=inputs(delta,obs[:,3:5],dt,obs[:,6:9],obs[:,9:])
            hidden=self.gru(self.encoder(z)[:,None],h[active][None].contiguous())[0][:,0]
            corr,vel,center,freq=self.decode(hidden,obs[:,6:7])
            out[active]=cat(obs[:,:3]+corr,vel,center,freq,hidden,obs[:,:3],dt*0+1,dt*0)
        return out.view(shape)

def weights(seed):
    return f'gate-{H}-{100+seed}.pt'

def load_world(file=None):
    net=GateModel()
    net.load_state_dict(torch.load(file or os.getenv('FILTER_WEIGHTS',weights(62)),weights_only=True,map_location='cpu'))
    return net.requires_grad_(False).eval()

def sequence(events):
    times=events[:,:,:1]
    rel=events[:,:,1:4]
    p=rel+events[:,:,6:9]
    delta=p.diff(dim=1,prepend=p[:,:1])
    dt=times.diff(dim=1,prepend=times[:,:1])
    return inputs(delta,events[:,:,4:6],dt,rel,events[:,:,9:]),times,rel[:,:,:1],p
