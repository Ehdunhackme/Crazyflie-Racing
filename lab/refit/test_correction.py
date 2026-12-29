"""Independent checks on the delay and speed terms, before flying."""
from types import SimpleNamespace
import numpy as np
import torch
from mpc import step_response
from .reserve import required
from .test_reserve import lp
from .recovery import correction,Variant

def preview(n,horizon):
    p=torch.rand(n,2)*1.6
    p[::4,1]=0.
    p[:3]=0.
    return SimpleNamespace(t=p,u=torch.rand(n,horizon,3)*2.-1.,
        err=(torch.rand(n,2,2)-.5)*(p>0.)[:,:,None],
        spread=torch.rand(n,2)*.7,seen=(p>0.).float(),age=torch.rand(n,2)*1.8)

def main():
    torch.manual_seed(39867)
    n,H=27,17
    z=preview(n,H)
    estimate=required(z,4)
    worst=0.
    for i in range(n):
        sample=[]
        for j in range(2):
            # Build each response element in a separate scalar loop.
            r=lambda v:step_response(v,(.115,.024)[j],.18)[0]
            G=np.array([[6.*(r(t*.1)-r((t-1.)*.1)) for t in 10.*when-np.arange(H)]
                        for when in z.t[i].tolist()])
            expected=lp(G,z.u[i,:,j+1].double().numpy(),z.err[i,:,j].numpy(),
                         z.spread[i].numpy()*(z.t[i].numpy()>0),4,1.)
            sample.append(expected)
        worst=max(worst,abs(max(sample)-estimate[i]))
    assert worst<1.e-6,worst
    a=z.u[:,0].clone()
    before=a.clone()
    v=torch.full((n,),5.2)
    unchanged,mask=correction(z,v,a,Variant(lag=-1))
    assert torch.equal(a,unchanged) and not mask.any()
    initial,mask0=correction(z,v,a,Variant(lag=0))
    late,mask4=correction(z,v,a,Variant(lag=4))
    assert 0<int(mask4.sum())<n
    assert torch.equal(a,before) and not mask4[:3].any()
    assert (late[:,0]<=initial[:,0]+1.e-6).all() and (initial[:,0]<=a[:,0]).all()
    assert torch.equal(late[:,1:],a[:,1:]) and late.abs().max()<=1.
    # A fresh measurement disables the conditional change, and a
    # genuinely old one retains exactly the unconditional action.
    gated,acted=correction(z,v,a,Variant(stale_only=True))
    assert (late[:,0]<=gated[:,0]+1.e-6).all() and (gated[:,0]<=a[:,0]).all()
    fresh=(z.age[:,0]<=.2)|(z.seen[:,0]<.5)
    old=(z.age[:,0]>=.66)&(z.seen[:,0]>.5)
    assert not acted[fresh].any() and torch.equal(gated[fresh],a[fresh])
    assert torch.equal(gated[old],late[old])
    assert old.any() and fresh.any()
    # No observation from another lane can change this command.
    for i in range(n):
        x=SimpleNamespace(**{k:t[i:i+1] for k,t in vars(z).items()})
        out,anyChange=correction(x,v[i:i+1],a[i:i+1],Variant())
        assert torch.equal(out[0],late[i]) and anyChange[0]==mask4[i]
    print('Worst 2D LP difference',worst,'early/late',int(mask0.sum()),int(mask4.sum()),'disabled exact')

if __name__=='__main__':main()
