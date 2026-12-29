"""Choose an aim point from two estimates without using gate labels.

One disk is centered on the predicted crossing, the other on the estimated
middle of the swing. Find the tightest ball in the convex-combination family
of Paquette & Vavasis (2019), Lemmas 3.1 and 3.2. The geometry is exact for
two overlapping Euclidean disks. Neither disk is a guaranteed confidence set.
"""
import torch

# Largest semi-major axis in this generator. This bound does not include
# error in the estimated equilibrium. The overlap is a planning prior.
SWING=.53

def enclosing(offset,radius,bound=SWING):
    """Return the fraction from the forecast towards the estimated center.

    offset is forecast minus equilibrium. Place a disk of radius "radius"
    about the forecast, one of radius "bound" about the equilibrium.
    If they disagree completely trust the smaller of the two disks. At
    identical centers the particular convex combination is inconsequential
    for the position, but we choose the smaller disk for the time derivative.
    """
    d2=offset.square().sum(-1)
    r2=radius.square()
    s2=bound**2
    usable=(d2>1.e-12)&(d2<=(bound+radius).square())
    fraction=((d2+r2-s2)/(2.*d2.clamp_min(1.e-12))).clamp(0.,1.)
    fraction=torch.where(usable,fraction,(radius>bound).to(radius.dtype))
    # For non-overlapping disks fraction is 0 or 1. This also returns
    # the selected radius without a square root of a negative value.
    size2=(1.-fraction)*r2+fraction*s2-fraction*(1.-fraction)*d2
    return fraction,size2.clamp_min(0.).sqrt()

def adjust(err,slope,offset,rate,radius,valid):
    # Keep the mixing coefficient fixed in the local sensitivity. The
    # equilibrium is stationary, so remove its share of the gate velocity
    # from the gate-minus-drone displacement per forward metre.
    fraction,_=enclosing(offset,radius)
    amount=(valid*fraction).unsqueeze(-1)
    return err-amount*offset,slope-amount*rate
