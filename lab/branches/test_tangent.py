"""Compare the four event sensitivities with independent trajectory estimates."""
import numpy as np
import torch
from fleet import Fleet
from pilot import physics
from .tangent import event_matrix

def path(lib,x,a):
    frames=[x]
    for u in a.unbind(1):frames.append(physics(frames[-1],u,lib))
    return torch.stack(frames,1)

def residual(f,cy,gate,j):
    rows=torch.arange(len(f))[:,None]
    left=f[rows,j,:3]
    right=f[rows,j+1,:3]
    d=(right-left)[:,:,0]
    ratio=(gate-left[:,:,0])/d
    assert d.min()>.15 and ratio.min()>0 and ratio.max()<1
    ea=cy[rows,j]-left[:,:,1:]
    eb=cy[rows,j+1]-right[:,:,1:]
    return ea+(eb-ea)*ratio[:,:,None],(eb-ea)/d[:,:,None]

@torch.no_grad()
def test():
    torch.set_num_threads(1)
    torch.manual_seed(257)
    lib=Fleet().lib
    n,h=64,13
    s=torch.zeros((n,17))
    s[:,2]=2.
    s[:,3]=1.
    s[:,7]=4.25
    s[:,13:]=(.027*9.81*.25)**.5
    u=torch.rand(n,h,3)*.52-.26
    f=path(lib,s,u)
    events=torch.randint(2,6,(n,2))
    events[:,1]+=6
    alpha=torch.rand(n,2)*.65+.17
    t=.1*(events+alpha)
    rows=torch.arange(n)[:,None]
    x=f[rows,events,0]*(1.-alpha)+f[rows,events+1,0]*alpha
    # Fixed gate positions at each knot. Rapid motion makes the time
    # derivative visible, even when the command change is longitudinal.
    clock=.1*torch.arange(h+1)[None,:]
    arg=clock*(3.+2.*torch.rand(n,1))+3.*torch.rand(n,1)
    gates=torch.stack([.50*arg.sin(),2.+.32*arg.cos()],dim=2)
    _,slope=residual(f,gates,x,events)
    J=event_matrix(lib,f[:,:-1],u,t,events,slope)
    fixed=event_matrix(lib,f[:,:-1],u,t,events,torch.zeros_like(slope))
    no_second=events.clone();no_second[:,1]=-1
    one=event_matrix(lib,f[:,:-1],u,t,no_second,slope)
    assert np.array_equal(one[:,:2],J[:,:2]) and (one[:,2:]==0).all()
    assert (event_matrix(lib,f[:,:-1],u,t,events*0-1,slope)==0).all()
    exact=[];approx=[];wrong=[]
    for i in range(12):
        delta=torch.randn_like(u)
        delta*=((1./delta.flatten(1).norm(dim=1))[:,None,None])
        if i%3==0:delta[:,:,1:]=0
        d=delta.flatten(1).numpy()
        pred=np.einsum('nkd,nd->nk',J,d)
        approx.extend(pred.ravel())
        wrong.extend(np.einsum('nkd,nd->nk',fixed,d).ravel())
        a,b=[residual(path(lib,s,u+v*.002*delta),gates,x,events)[0] for v in [-1,1]]
        exact.extend(((a-b)/.004).numpy().ravel())
    rel=lambda v:np.linalg.norm(np.subtract(exact,v))/np.linalg.norm(exact)
    assert rel(approx)<.02 and rel(wrong)>.10
    print('event sensitivity relative L2 error, moving time',rel(approx),'fixed time',rel(wrong))
if __name__=='__main__':test()
