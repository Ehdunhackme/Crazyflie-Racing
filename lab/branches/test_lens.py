"""Numerical and in-loop checks for the two-disk aim point."""
import numpy as np
import torch
from dataclasses import replace
from fleet import Fleet
from pilot import weights,load_world
from confidence_model import at_horizon
from .lens import enclosing,SWING
from .lookahead import Preview,rollout,race
from .test_lookahead import load_pilot
from .courses import PILOT

def geometry():
    # Scalar search over mixing factors. The squared enclosing radius is
    # quadratic, so half the grid spacing bounds the minimizer error.
    rng=np.random.default_rng(53042)
    samples=rng.normal(size=(240,2))*.24
    lengths=np.linalg.norm(samples,axis=1)
    radii=np.maximum(lengths-SWING+.0001,rng.uniform(.01,.95,len(samples)))
    assert (radii+SWING>lengths).all()
    alpha,size=enclosing(torch.from_numpy(samples),torch.from_numpy(radii))
    u=np.linspace(0.,1.,4001)
    theta=np.linspace(0.,2*np.pi,4001)
    circle=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    worst=0.
    partial=0
    for p,d,r,a,t in zip(samples,lengths,radii,alpha.numpy(),size.numpy()):
        costs=(1.-u)*r*r+u*SWING**2-u*(1.-u)*d*d
        assert abs(a-u[costs.argmin()])<.000126
        assert -1.e-12<costs.min()-t*t<1.e-7
        center=(1.-a)*p
        for arc in (circle*SWING,p+circle*r):
            valid=(np.linalg.norm(arc-p,axis=1)<=r+1.e-12)&(np.linalg.norm(arc,axis=1)<=SWING+1.e-12)
            if valid.any():
                excess=np.linalg.norm(arc[valid]-center,axis=1)-t
                worst=max(worst,excess.max())
        # Lower bound from two antipodal boundary points in the overlap.
        direction=np.r_[-p[1],p[0]]/d
        pair=np.array([center+t*direction,center-t*direction])
        assert np.linalg.norm(pair,axis=1).max()<=SWING+1.e-10
        assert np.linalg.norm(pair-p,axis=1).max()<=r+1.e-10
        partial+=0.<a<1.
    assert worst<1.e-10 and partial>=40
    a,r=enclosing(torch.tensor([[0.,0.],[.9,0.],[1.8,1.]]),torch.tensor([.6,.1,.6]))
    assert a.tolist()==[1.,0.,1.]
    print('Geometry',len(samples),'disks,',int(partial),'interior weights, excess',worst)

@torch.no_grad()
def numerical():
    # Check both gate identities independently with a closed-form oscillator.
    net=load_pilot()
    sim=Fleet()
    w=load_world(weights(62))
    cfg=Preview(lens=True)
    counter=np.zeros(4,int)
    maxerr=0.
    def inspect(j,x,a,bias,tape,d):
        nonlocal maxerr
        if j%7:return
        fixed=rollout(sim.lib,w,net,x,bias,replace(cfg,lens=False))
        assert torch.equal(fixed.u,tape.u) and torch.equal(fixed.t,tape.t)
        n=len(x.state)
        gate=x.gates.flatten(0,1)
        seen=tape.t.flatten()>0
        if not seen.any():return
        t=tape.t.flatten()
        steps=tape.interval.flatten().clamp_min(0)
        before=steps*.1
        f=((t-before)*10.).clamp(0.,1.)[:,None]
        def closed(dt):
            phase=gate[:,7:8]*dt[:,None]
            return gate[:,5:7]*phase.cos()+gate[:,3:5]*phase.sin()/gate[:,7:8].clamp_min(.1)
        c=(1-f)*closed(before)+f*closed(before+.1)
        q=net.uncertainty_state(x.gates,x.count)
        spread=at_horizon(q,gate[:,-1]+t,1,2)
        multiplier,_=enclosing(c,spread)
        moved=c*(seen*multiplier)[:,None]
        delta=fixed.err-tape.err
        dev=(delta.flatten(0,1)-moved).abs().max().item()
        maxerr=max(maxerr,dev)
        counter[:2]+=(tape.t>0).sum(0).numpy()
        counter[2:]+=(delta.norm(dim=2)>.001).sum(0).numpy()
        assert torch.equal(net.sample(x,bias)[0],tape.u[:,0])
        assert (a.abs()<=1.).all()
        assert (np.abs(tape.u.numpy()+d)<1.+1.e-6).all()
    m=race(sim,w,net,PILOT[1],2.,20,cfg,inspect)
    assert (m[:,1]>0).all() and counter.min()>0 and maxerr<.00004,(counter,maxerr)
    print('2 gates, moved >1mm',counter.tolist(),'max error',maxerr)

if __name__=='__main__':
    torch.set_num_threads(1)
    geometry()
    numerical()
