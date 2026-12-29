"""Check the actuator projection, observable prefix and PPO gate rewards."""
import numpy as np, torch
from .authority import limit,Limit
from .student import innovation
from .train import starting_point
from .train_data import measure,reset_state,step
from .courses import PILOT,starts
from .ppo import credit
from pilot import Fleet,C,load_world,weights,physics
from feedback import hits

def scalar(x,a):
    # Ask for the most collective thrust allowed under a 45% differential.
    w,r,p,y=x[3:7]
    dr,dp,dy=x[10:13]
    pitch=.045*(.6*a[0]-2*(w*p-r*y))-.0047*dp
    roll=.045*(.6*a[1]+2*(w*r+p*y))+.0047*dr
    yaw=-.02*y-.0045*dy
    tilt=max(.65,1-2*(p*p+r*r))
    def okay(z):
        collective=.027*(9.81+6*z)/tilt/4
        return all(collective+.45*d<=.115 for d in (
            roll-pitch+yaw,-roll-pitch-yaw,-roll+pitch+yaw,roll+pitch-yaw))
    lo,hi=-.25,1.
    for _ in range(48):
        z=(lo+hi)/2
        if okay(z):lo=z
        else:hi=z
    return min(a[2],lo)

def test_box():
    m=2048
    torch.manual_seed(37)
    x=torch.randn(m,17,dtype=torch.float64)
    x[:,3]+=3.
    x[:,3:7]/=x[:,3:7].norm(dim=1,keepdim=True)
    x[:,10:13]*=5.
    a=torch.rand(m,3,dtype=torch.float64)*2.-1.
    rule=Limit(.45)
    assert torch.equal(limit(x,a,Limit()),a)
    y=limit(x,a,rule)
    z=torch.tensor([scalar(s,q) for s,q in zip(x.numpy(),a.numpy())],dtype=torch.float64)
    err=(y[:,2]-z).abs().max().item()
    assert err<1.e-12 and torch.equal(y[:,:2],a[:,:2])
    assert torch.equal(y,limit(x,y,rule)) and (y[:,2]<=a[:,2]).all()
    assert (y.abs()<=1).all()
    assert ((y[:,2]<a[:,2])&(y[:,2]>-.25)).sum()>64
    a=a.requires_grad_(True)
    f=limit(x,a,rule)
    u,v=torch.randn_like(a),torch.randn_like(a)
    d=torch.autograd.grad((u*f).sum(),a)[0]
    grad=(d*v).sum(1)
    with torch.no_grad():
        numeric=(u*(limit(x,a+1.e-7*v,rule)-limit(x,a-1.e-7*v,rule))).sum(1)/2.e-7
    assert torch.allclose(grad,numeric,atol=1.e-7,rtol=1.e-6)
    print('2048 projections, maximal error',err,'gradient error',float((numeric-grad).abs().max()))

@torch.no_grad()
def prefix():
    sim=Fleet()
    w=load_world(weights(62))
    net=starting_point(62,True)
    net.limit=Limit(.45)
    b=PILOT[1]
    times=starts(b)
    sim.lib.set_gate_speed(C.c_double(2.))
    def trace(q):
        h=reset_state(sim,b,q)
        bias=h.previous.clone()
        before=None
        log=[]
        for j in range(64):
            x=measure(sim,w,h)
            bias=innovation(bias,x.state,before)
            a,ref,z=net.sample(x,bias)
            log.append(torch.cat((x.state,z,a),dim=1))
            before=physics(x.state,a,sim.lib)
            h=step(sim,x,a)
        events=hits(sim)
        cost=credit(events,len(log))
        m=events[:,:,4][events[:,:,0]>0]
        amount=sum(.2*int(d<.15)+min(.45,max(.32-d,0.))+2.*max(.55-d,0.)**2 for d in m)
        assert abs(amount-cost.sum().item())<.0001
        return torch.stack(log)
    short,long=trace(10),trace(20)
    common=torch.tensor(np.arange(64)[:,None]<times[None,:]+10)
    # With staggered outages, lanes that have *already* recovered change the
    # packed GRU's active batch size. Check float drift in unrelated lanes.
    drift=(short[common]-long[common]).abs().amax()
    assert drift<.001 and (short[~common]!=long[~common]).any()
    print('Staggered outages, common lane ticks',int(common.sum()),'max float drift',float(drift))
    # Restrict each intervention to one reopening time. Now the entire
    # packed batch has the identical prefix, including the active row count.
    for cutoff in (29,39,49):
        span=np.where(times<cutoff,np.minimum(20,cutoff-times),20)
        changed=trace(span)
        assert torch.equal(changed[:cutoff],long[:cutoff])
        assert (changed[cutoff:]!=long[cutoff:]).any()
    print('Three matched batch prefixes bitwise equal. PPO crossing costs conserved.')

if __name__=='__main__':
    torch.set_num_threads(1)
    test_box()
    prefix()
