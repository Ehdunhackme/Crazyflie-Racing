"""A causal, shared-radius fit to a single gate. Only tracked detections enter."""
import torch

WINDOW=28
# Original state is xyz, transverse velocity, phase offsets, angular frequency.
# Linear state is xyz, phase offsets, sine coefficients, radius ratio.
UNITS=(.18,.09,.09,.10,.075,.10,.075,.043,.42)

def state(g):
    x=g.double()
    w=x[:,7:8].clamp_min(.25)
    return torch.cat([x[:,:3],x[:,5:7],x[:,3:5]/w,torch.ones_like(w),w],1)

def view(z):
    w=z[:,8:9].clamp(.65,7.)
    return torch.cat([z[:,:3],z[:,5:7]*w,z[:,3:5],w],1)

def undo(events):
    """Events have the same 14 columns as observations.pt, oldest first."""
    stamp=events[:,:,:1]
    rel=events[:,:,1:4]
    # Predicted relative position at each detection. The previous track
    # velocity has no x component. Use linear interpolation for ego speed.
    t=stamp.diff(dim=1,prepend=stamp[:,:1]).clamp_min(0.)
    drift=torch.cat([torch.zeros_like(t),events[:,:,4:6]],-1)
    v=events[:,:,9:12]
    old=v.roll(1,1)
    avg=.5*(v+old)+(v-old)*(.05/t.clamp_min(.1))
    before=rel.roll(1,1)+t*(drift.roll(1,1)-avg)
    raw=(rel-.24*before)/.76
    return torch.where((t>.04)&(t<.55),raw,rel)

def restrict(measured,j):
    # Current row and the previous WINDOW-1 measurements, no future values.
    idx=j[:,None]-torch.arange(measured.shape[1])
    valid=idx>=0
    ref=measured[torch.arange(len(j))[:,None],idx.clamp_min(0)]
    raw=ref[:,:,1:4]
    pos=ref[:,:,4:7]
    dt=ref[:,:,0]-ref[:,0:1,0]
    return dt,raw,pos,valid

def observations(events):
    tape=torch.cat([events[:,:,:1],undo(events),events[:,:,6:9]],2)
    return tape.double()

def system(z,dt,d,p,valid):
    """Jacobian of residuals. Each detection yields depth and two bearings."""
    n,h=dt.shape
    t=dt*z[:,8:9]
    u=t.cos()
    v=t.sin()
    depth=d[:,:,0].clamp_min(.25)
    bearing=d[:,:,1:]/depth.unsqueeze(-1)
    offset=z[:,None,3:5]
    amplitude=z[:,None,5:7]
    xy=z[:,None,1:3]+offset*(u-1.)[:,:,None]+amplitude*v[:,:,None]
    dx=z[:,0:1]-p[:,:,0]
    error=xy-p[:,:,1:]-bearing*dx.unsqueeze(-1)
    remaining=dx-z[:,7:8]*depth
    r=torch.cat([remaining[:,:,None],error],2)
    J=z.new_zeros(n,h,3,9)
    J[:,:,0,0]=1.
    J[:,:,0,7]=-depth
    J[:,:,1:,0]=-bearing
    J[:,:,1:,8]=dt[:,:,None]*(amplitude*u[:,:,None]-offset*v[:,:,None])
    for axis in (1,2):
        J[:,:,axis,axis]=1.
        J[:,:,axis,axis+2]=u-1.
        J[:,:,axis,axis+4]=v
    # The uncertainty grows with distance, faster in depth. Cauchy
    # reweighting reduces the impact of a short visible arc.
    sx=.012+.0016*depth.square()
    sy=.009+.0034*depth
    base=torch.stack((sx,sy,sy),2)
    use=valid & (d[:,:,0]>.25) & (d[:,:,0]<13.) & (dt>=-3.5)
    mult=(use.double().unsqueeze(-1)/base)
    weight=mult*(1.+(r/(4.*base)).square()).rsqrt()
    return J,r,weight

def solve(J,b):
    """Eliminate eight linear variables. The last column is frequency."""
    # J and b also include the normalized prior rows. Solve two right
    # hand sides in the first block, then the scalar Schur complement.
    ht=J.transpose(1,2)
    H=ht@J
    g=ht@b.unsqueeze(-1)
    m=H[:,:8,:8]
    a=H[:,:8,8:]
    pair=torch.cat([g[:,:8],a],-1)
    y,p=torch.cholesky_solve(pair,torch.linalg.cholesky(m)).split(1,2)
    curvature=H[:,8:,8:]-a.transpose(1,2)@p
    delta=(g[:,8:]-a.transpose(1,2)@y)/curvature
    z=torch.cat([y-p*delta,delta],1).squeeze(-1)
    return z,curvature.reshape(-1)

def adjust(prior,observed,steps=2):
    z0=state(prior)
    z=z0
    scale=z0.new_tensor(UNITS)
    eye=torch.eye(9,dtype=z0.dtype).expand(len(z0),9,9)
    dt,d,p,ok=observed
    evidence=[]
    for j in range(steps):
        J,r,w=system(z,dt,d,p,ok)
        lhs=(w[...,None]*J*scale).flatten(1,2)
        rhs=(-w*r).flatten(1)
        a=torch.cat([lhs,eye],1)
        b=torch.cat([rhs,(z0-z)/scale],1)
        step,curv=solve(a,b)
        evidence.append(torch.stack([rhs.square().sum(1)/ok.sum(1).clamp_min(1),curv],1))
        dz=((z-z0)/scale+step).clamp(-3.,3.)
        z=z0+scale*dz
    out=view(z).to(prior)
    return out,torch.cat([*evidence,(z-z0)/scale],1).to(prior)
