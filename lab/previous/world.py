"""Gate dynamics, using a recurrent observer and a learned oscillatory prior.
Observations carry no true motion parameters or future labels.
"""
from fleet import *
from torch.nn import functional as F
H=320
W=5+3+H+2+2
cat=lambda *x:torch.cat(x,-1)
class GateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(5,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.gru=nn.GRU(128,H,batch_first=True)
        self.head=nn.Sequential(nn.Linear(H,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,7))
    def decode(self,h):
        raw=self.head(h)
        return .08*raw[...,:2].tanh(),raw[...,2:4].tanh()*2.3,raw[...,4:6].tanh()*.6,3.7+3.0*raw[...,6:].tanh()
    def step(self,s,m=None):
        shape=s.shape
        p,v,c,w,h,last,seen,age=s.reshape(-1,W).split([3,2,2,1,H,2,1,1],1)
        phase=.1*w
        cs=phase.cos();sn=phase.sin()
        cp=c*cs+v*sn/w.clamp_min(.1)
        vp=v*cs-w*c*sn
        pos=cat(p[:,:1],p[:,1:]+cp-c)
        out=cat(pos,vp,cp,w,h,last,seen,(age+.1)*seen)
        if m is not None:
            m=m.reshape(-1,6)
            idx=m[:,5].bool()
            obs=m[idx]
            dt=(age[idx]+.1)*seen[idx]
            diff=(obs[:,1:3]-last[idx])*seen[idx]
            inp=cat(diff*10,obs[:,3:5],dt*5)
            hidden=self.gru(self.encoder(inp.clamp(-8,8))[:,None],h[idx][None].contiguous())[0][:,0]
            corr,vel,center,freq=self.decode(hidden)
            x=obs[:,:1]+.65*seen[idx]*(p[idx,:1]-obs[:,:1])
            out[idx]=cat(x,obs[:,1:3]+corr,vel,center,freq,hidden,obs[:,1:3],dt*0+1,dt*0)
        return out.view(shape)
def sequence(data):
    # Compress each trajectory into actual measurement updates, preserving elapsed time.
    mask=(data[:,:,5]>.5)&(data[:,:,12]>.5)
    order=(torch.arange(36)[None,:]+100*(~mask)).argsort(1)
    n=len(data)
    obs=data[torch.arange(n)[:,None],order]
    dy=obs[:,:,1:3].diff(dim=1,prepend=obs[:,:1,1:3])
    dt=order.diff(dim=1,prepend=order[:,:1])*.1
    inp=cat(10*dy,obs[:,:,3:5],5*dt[:,:,None])
    return inp,order,mask.sum(1)
def load_world():
    net=GateModel()
    net.load_state_dict(torch.load('gate.pt',weights_only=True))
    return net.requires_grad_(False).eval()
