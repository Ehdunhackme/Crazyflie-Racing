"""Numerical checks on motion loss and the directional cost fit."""
from pathlib import Path
import numpy as np
import torch
from .train import starting_point
from .paired import collect
from .objective import moving,fit,Slope,directional
from .sim import Branch
from .courses import PILOT
from pilot import load_world,weights

def test():
    torch.set_num_threads(1)
    torch.manual_seed(81)
    net=starting_point(62,True)
    w=load_world(weights(62))
    sim=Branch()
    data,_,_=collect(sim,w,net,PILOT[-1],2.,16,np.random.default_rng(65),offset=3,pulse=.5)
    d=data.select(torch.arange(160))
    # Keep the pulse away from action clipping while testing the first
    # command derivative. Future commands still use feedback and saturation.
    ref=d.cmd.clamp(-.91,.91).requires_grad_(True)
    value=moving(sim,w,net,d,ref,horizon=5)
    gradient=torch.autograd.grad(value,ref)[0]
    numeric=[]
    estimates=[]
    with torch.no_grad():
        for i in range(16):
            pulse=torch.randn_like(ref)
            estimates.append(float((gradient*pulse).sum()))
            pair=[moving(sim,w,net,d,ref+sign*.001*pulse,horizon=5) for sign in (1,-1)]
            numeric.append(float((pair[0]-pair[1])/.002))
    s=np.corrcoef(estimates,numeric)[0,1]
    rel=np.abs(np.array(numeric)-estimates).mean()/np.mean(np.abs(estimates))
    print('First command, 16 directions, correlation and relative MAE',s,rel)
    assert s>.98 and rel<.08
    # Recover a nonzero linear cost slope from a known signed perturbation.
    slope=torch.tensor([.03,-.17,.13])
    data.target=(data.delta*slope).sum(1)
    model=Slope()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,foreach=False)
    first=data.select(torch.arange(800))
    tail=data.select(slice(800,None))
    fit(model,opt,first,200)
    err=(directional(model(tail),tail)-tail.target).square().sum()/tail.target.square().sum()
    print('Known slope, relative squared error',float(err))
    assert err<.1
    sim.close()
if __name__=='__main__':test()
