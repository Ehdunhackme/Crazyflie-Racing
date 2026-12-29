"""Gate dynamics, using a recurrent observer and a learned oscillatory prior.
Observations carry no true motion parameters or future labels.
"""
from fleet import *
from torch.nn import functional as F
H=96
W=5+3+H+2+2
cat=lambda *x:torch.cat(x,-1)
class GateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.gru=nn.GRU(64,H,batch_first=True)
        self.head=nn.Sequential(nn.Linear(H,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,7))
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
def fit():
    torch.manual_seed(146)
    d=torch.load('tracks.pt',weights_only=True)
    inp,order,count=sequence(d)
    model=GateModel()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=np.inf
    def run(idx,train):
        # One sampled prefix per trajectory; fit the complete next two seconds.
        length=count[idx].clamp(1,18)
        j=(torch.rand(len(idx))*length).long() if train else (length-1).clamp(max=8)
        t=order[idx,j]
        xx=inp[idx,:18].clamp(-8,8)
        h=model.gru(model.encoder(xx))[0][torch.arange(len(idx)),j]
        corr,v,c,w=model.decode(h)
        t1=t[:,None]+torch.arange(21)
        valid=(t1<36)
        y=d[idx[:,None],t1.clamp(max=35)]
        good=valid&(y[:,:,12]>0)
        angle=w*torch.arange(21)*.1
        co=angle.cos()[:,:,None];si=angle.sin()[:,:,None]
        fut=(y[:,0,1:3]+corr-c)[:,None]+co*c[:,None]+si*(v/w)[:,None]
        vel=co*v[:,None]-si*(w*c)[:,None]
        e=(fut-y[:,:,7:9]).norm(dim=2)
        dv=(vel-y[:,:,9:11]).square().sum(2)
        loss=((e.square()+.035*dv)*good).sum()/good.sum()+.5*(e[:,0].square()+.055*dv[:,0]).mean()
        return loss,e[good].mean()
    with open('world.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['update','train_loss','validation_loss','mae_m'])
        for i in range(1,3601):
            opt.param_groups[0]['lr']=.00016+.00185*(.5+.5*np.cos(i*np.pi/3600))
            loss,_=run(torch.randint(len(d)-1000,(224,)),True)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if i%150==0:
                with torch.no_grad():vl,err=run(torch.arange(len(d)-1000,len(d)),False)
                row=[i,loss.item(),vl.item(),err.item()]
                writer.writerow(row);f.flush();print(row,flush=True)
                if vl.item()<best:
                    torch.save(model.state_dict(),'gate.pt');best=vl.item()
def load_world():
    net=GateModel()
    net.load_state_dict(torch.load('gate.pt',weights_only=True))
    return net.requires_grad_(False).eval()
if __name__=='__main__':fit()
