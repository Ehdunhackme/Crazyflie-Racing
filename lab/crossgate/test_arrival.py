"""Cross-check the new adjoint against finite differences and a reference QP."""
import numpy as np
import torch
from fleet import Fleet
from branches.test_tangent import path,residual
from branches.tangent import event_matrix
from .arrival import sensitivity,update

@torch.no_grad()
def run():
    from scipy.optimize import lsq_linear
    torch.manual_seed(62007)
    n,h=48,16
    s=torch.zeros((n,17))
    s[:,2]=2.1
    s[:,3]=1.
    s[:,7]=4.
    s[:,13:]=(.027*9.81*.25)**.5
    u=torch.rand(n,h,3)*.48-.24
    lib=Fleet().lib
    f=path(lib,s,u)
    cuts=torch.randint(2,6,(n,2))
    cuts[:,1]+=9
    frac=torch.rand(n,2)*.55+.20
    rows=torch.arange(n)[:,None]
    d=f[rows,cuts+1,0]-f[rows,cuts,0]
    x=f[rows,cuts,0]+frac*d
    theta=.1*torch.arange(h+1)[None,:]*(3.+2.*torch.rand(n,1))
    center=torch.stack([.45*theta.sin(),2.+.28*theta.cos()],dim=2)
    e,slope=residual(f,center,x,cuts)
    time=(cuts+frac)*.1
    last=torch.arange(n)%2
    ar=torch.arange(n)
    fixed=cuts.clone()
    fixed[last==0,1]=-1
    J=sensitivity(lib,f[:,:-1],u,time,fixed,slope,last,d[ar,last])
    old=event_matrix(lib,f[:,:-1],u,time,fixed,slope)
    assert np.allclose(old,J[:,:4],atol=1.e-6)
    assert (J.reshape(n,5,h,3).transpose(0,2,1,3)[torch.arange(h)[None,:]>cuts[ar,last,None]]==0).all()
    def evaluate(a):
        frames=path(lib,s,a)
        before=frames[ar,cuts[ar,last],0]
        after=frames[ar,cuts[ar,last]+1,0]
        t=(x[ar,last]-before)/(after-before)
        assert (t>0.).all() and (t<1.).all()
        return (.1*t).numpy()
    approx=[]
    empirical=[]
    for i in range(15):
        z=torch.randn_like(u)
        if i%2==0:z[:,:,1:]=0.
        z/=z.flatten(1).norm(dim=1)[:,None,None]
        approx.extend(np.einsum('ij,ij->i',J[:,4],z.flatten(1).numpy()))
        empirical.extend((evaluate(u-.004*z)-evaluate(u+.004*z))/.008)
    rel=np.linalg.norm(np.subtract(approx,empirical))/np.linalg.norm(empirical)
    assert rel<.01,rel
    e[last==0,1]=0.
    penalty=.035
    strength=np.full(n,9.)
    cand=update(J,u,e,strength)
    shift=(cand-u).flatten(1).numpy()
    worst=0.
    for i in range(n):
        A=np.vstack((J[i,:4]/np.sqrt(penalty),np.eye(3*h)))
        b=np.r_[e[i].flatten().numpy()/np.sqrt(penalty),strength[i]*J[i,4]]
        result=lsq_linear(A,b,bounds=(-.34,.34),tol=1.e-12)
        assert result.success
        worst=max(worst,np.abs(shift[i]-result.x).max())
    assert worst<5.e-6,worst
    print(n*15,'directional time checks. Relative L2 error',rel)
    print(n,'reference QPs. Max command error',worst)

if __name__=='__main__':
    torch.set_num_threads(1)
    run()
