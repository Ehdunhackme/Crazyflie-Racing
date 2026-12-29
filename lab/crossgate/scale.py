"""Estimate range from position change and the apparent radius, with motion along x.

The tracker returns range using a fixed assumed radius. In a noiseless view,
world = measured range + camera position = beta X + (1 - beta) camera,
where X is the fixed plane and beta is assumed radius divided by true radius.
Use the same sufficient statistics for a sequence or a streaming update.
"""
import torch

DIM=14
def contribution(world,depth):
    x=world.double()-depth.double()
    z=world.double()
    # Both fits include the current reading. The second de-emphasizes
    # distant noisy circles, with a finite weight even at close range.
    terms=torch.stack([torch.ones_like(x),x,z,x*x,x*z,z*z],-1)
    second=(4./depth.double().clamp_min(4.)).pow(3)
    return torch.stack([terms,terms*second[...,None]],dim=-2)

def summary(stats,world,depth,estimate):
    size,sx,sz,sxx,sxz,szz=stats.unbind(-1)
    inv=size.clamp_min(1.e-6).reciprocal()
    mx=sx*inv
    mz=sz*inv
    xx=(sxx-sx*mx).clamp_min(0.)
    xz=sxz-sx*mz
    zz=(szz-sz*mz).clamp_min(0.)
    # A ridge prior toward a radius of .75 m. Include unregularized
    # information but do not divide by zero on a single sighting.
    m=(xz/(xx+1.4)).clamp(-.10,.10)
    residual=((zz-2.*m*xz+m.square()*xx).clamp_min(0.)*inv).sqrt()
    plane=mz+(mz-mx)*m/(1.-m)
    delta=plane-estimate[...,None]
    z=torch.stack([4.*delta,8.*m,xx.log1p()*.45,12.*residual,
                   (xz/(xx+.01)).clamp(-.3,.3)*6.,
                   (mz-world[...,None])*6.],-1).flatten(-2)
    return torch.cat([z,depth[...,None]*.2,
                      ((world-estimate)/(depth.abs()+.2))[...,None]*12.],-1).float().clamp(-5.,5.)
