"""A compact feedback policy around the coupled actor. No label API calls.

Policy variables are constant through an episode. Tune with paired rollouts.
The model has no access to the true wind, physical parameters or gate speed.
"""
from pilot import *
from refine import step_response
from course import starts

#            cap   share launch thrust  straight bend   launchV  gain  log damp  forward  second  adapt  yaw  lift
KEYS = ('cap','share','launch','brake','bias','bend','sprint','gain','ld','forward','second','adapt','turn','lift','age','missing')
CENTER = np.array([1.11, .42, .84, .14, .02, .035, .00, 1., np.log(.06), .55, .35, .7, 1., 1., .15, .14],np.float32)
SCALE  = np.array([.06, .24, .12, .11, .04,.05,.09,.22, .6,.25,.20, .4,.12,.11,.15,.12],np.float32)
LOW    = np.array([.94,.0,.4,.0,-.14,-.1,-.32,.2,-5.,.0,.01,-.1,.55,.55,.0,.0],np.float32)
HIGH   = np.array([1.22,1.,1.08,.48,.19,.25,.36,2.,-1.4,1.3,1.,1.6,1.5,1.6,.5,.55],np.float32)
def params(theta=None,n=N):
    if theta is None:theta=np.zeros(len(CENTER))
    y=np.clip(CENTER+np.asarray(theta,np.float32)*SCALE,LOW,HIGH)
    return torch.from_numpy(np.broadcast_to(y,(n,len(CENTER))).copy())

def project(a,cap,share):
    # Interpolate between radial projection and preserving lateral authority.
    x,y,z=a.clamp(-1,1).unbind(-1)
    fac=(cap/torch.sqrt(x*x+y*y+1.e-6)).clamp(max=1)
    y=y*(fac+(1.-fac)*share)
    x=x.sign()*torch.minimum(x.abs(),(cap.square()-y.square()).clamp_min(0.).sqrt())
    return torch.stack((x,y,z),1)

def request(net,s,g,u,v):
    cap,share,launch,brake,bias,bend,sprint,_,_,_,_,_,turn,lift,age,missing=v
    x=feature(g,s,u)
    ax,ay,az=net(x).unbind(-1)
    # A near-hover launch should leave authority for lateral corrections.
    low=((3.6-s[:,7])*.42).clamp(0.,1.)
    # Speed moderation uses the age of actual sightings. A currently stale
    # track with no second gate estimate makes the next turn less predictable.
    stale=torch.maximum((g[:,0,-1]-.25).clamp(0.,1.),1.-g[:,0,-2])
    fast=((s[:,7]-2.9)*.70).clamp(0.,1.)
    caution=stale*fast*(age+missing*(1.-g[:,1,-2]))
    ax=ax+bias-bend*x[:,-1]*g[:,1,-2]+sprint*low-caution
    ax=torch.minimum(ax,1.-low*(1.-launch+brake*ay.abs().clamp_max(1.)))
    return project(torch.stack((ax,ay*turn,az*lift),1),cap,share)

@torch.no_grad()
def predict(world,net,lib,s,g,u,p,bias,steps=14):
    n=len(s)
    v=p.unbind(-1)
    which=torch.zeros(n,dtype=torch.long)
    rows=torch.arange(n)
    time=s.new_zeros(n,2);error=s.new_zeros(n,2,2);slope=s.new_zeros(n,2,2)
    for j in range(steps):
        a=request(net,s,g,u,v)
        if j==0:first=a
        y=physics(s,a,lib)
        # A leaky estimate of the last velocity innovation (m/s over 0.1 s).
        du=bias*v[11][:,None]*np.exp(-.19*j)
        y[:,:3]+=du*.05
        y[:,7:10]+=du
        gp=world.step(g)
        old=g[:,0,:3]-s[:,:3]
        new=gp[:,0,:3]-y[:,:3]
        cross=(old[:,0]>0)&(new[:,0]<=0)&(g[:,0,-2]>.5)
        if cross.any():
            i=rows[cross]; k=which[cross]
            dx=(old[i,0]-new[i,0]).clamp_min(.01)
            frac=(old[i,0]/dx).clamp(0,1)
            delta=new[i,1:]-old[i,1:]
            time[i,k]=(j+frac)*.1
            error[i,k]=old[i,1:]+frac[:,None]*delta
            slope[i,k]=delta/dx[:,None].clamp_min(.15)
            which[i]+=1
            gp[i,0]=gp[i,1]
            gp[i,1]=0.
        s,g,u=y,gp,a
    return first,time.numpy(),error.numpy(),slope.numpy()

def correct(first,times,error,slope,p,steps=14,prefer=None):
    """Regularized crossing solve with optional forward progress objective.

    In normalized input coordinates d, minimize
      ||W^.5 (e - A d)||^2 + exp(ld) ||d - d_ref||^2.
    d_ref is a decaying sequence of forward controls, computed on the
    nominal trajectory. Only the first 3 components are applied.
    """
    n=len(first)
    cap,share,_,_,_,_,_,gain,ld,forward,second,_,_,_,_,_=p.unbind(-1)
    rem=times[:,:,None,None]-.1*np.arange(steps+1)[None,None,:,None]
    response=step_response(rem,np.array([.115,.024]),.18)[0]
    M=6.*(response[:,:,:-1]-response[:,:,1:])
    A=np.zeros((n,2,2,steps,3))
    A[:,:,0,:,1]=M[:,:,:,0]
    A[:,:,1,:,2]=M[:,:,:,1]
    A[:,:,:,:,0]=forward.numpy()[:,None,None,None]*slope[:,:,:,None]*M[:,:,None,:,0]
    A=A.reshape(n,4,-1)
    dual=A@A.transpose(0,2,1)
    d=np.exp(ld.numpy())
    ix=np.arange(4)
    dual[:,ix,ix]+=np.column_stack([d,d,d/second.numpy(),d/second.numpy()])
    rhs=error.reshape(n,4,1)
    if prefer is not None:
        ref=prefer[:,None]*np.exp(-.54*np.arange(steps))[None,:]
        rhs=rhs-A[:,:,::3]@ref[:,:,None]
    correction=(A[:,:,:3].transpose(0,2,1)@np.linalg.solve(dual,rhs)).squeeze(-1)
    if prefer is not None:correction[:,0]+=prefer
    correction[:,0]*=forward.numpy()
    a=first+gain[:,None]*torch.from_numpy(correction.astype(np.float32)).clamp(-.35,.35)
    return project(a,cap,share)

@torch.no_grad()
def race(sim,w,net,base,loss,first,span,p,callback=None,mode='adaptive',limit=200,guard=None,uncertainty=None,geometry=None,reserve_turn=None,pace=None,objective=None):
    h,k,u=reset(sim,base,loss,first,span)
    live=torch.ones(N,dtype=torch.bool)
    bias=torch.zeros(N,3)
    counts=torch.zeros(N,10,dtype=torch.long) if uncertainty is not None or geometry is not None else None
    predicted=None
    for t in range(limit+1):
        x=sim.dump()
        hn=observe_world(w,h,x)
        if mode=='staticpos':
            blank=(t>=first)&(t<first+span)
            hn[blank,:,:3]=h[blank,:,:3]
            # Intervene only on explicit kinematics. Keep GRU memory so the
            # next detected image can reinitialize the oscillator.
            hn[blank,:,3:7]=0.
        h=hn
        s=x[:,:17]
        g=pair(h,k)
        if counts is not None:counts[:,:8]+=x[:,22::6].long()
        if geometry is not None:g=geometry(g,h,k,s,counts)
        if predicted is not None:
            bias=.35*bias+.65*(s[:,7:10]-predicted[:,7:10]).clamp(-.18,.18)
        stop=not live.any() or t==limit
        # Speed incentives are held fixed through one linearization, then
        # recomputed from new evidence. Do not mutate the fitted settings.
        gains=pace(s,g,k,p) if not stop and pace is not None else p
        if stop:act=u
        elif mode=='noprojection':act=request(net,s,g,u,gains.unbind(-1))
        else:
            forecast=predict(w,net,sim.lib,s,g,u,gains,bias)
            prefer=objective(s,k,forecast[1],forecast[2]) if objective is not None else None
            act=correct(*forecast,gains,prefer=prefer)
            if reserve_turn is not None:act=reserve_turn(s,act,forecast[1],forecast[2],g)
        if not stop and uncertainty is not None:
            act=uncertainty(s,g,act,k,counts)
        if not stop and guard is not None:act=guard(s,act,sim.lib)
        if callback:callback(t,s,g,u,k,live,act)
        if stop:break
        predicted=physics(s,act,sim.lib)
        sim.advance(act,False)
        u=act
        k=torch.tensor(sim.meta[:,2]).long()
        live=torch.tensor(sim.meta[:,1]==0)
    return sim.meta.copy(),None

def hits(sim):
    """For scoring only, after the episode."""
    out=np.zeros((N,8,5))
    for i in range(N):sim.lib.crossings(i,C.c_void_p(out[i].ctypes.data))
    return out
