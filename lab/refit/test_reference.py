"""Check the previous path is unchanged and extra requests decline with margin."""
from types import SimpleNamespace
from dataclasses import replace
import torch
import numpy as np
from .pace import permit,reference
from .recovery import Variant
from branches.track import PREVIEWS
from crossgate.pace import faster

def test():
    n=8
    dtype=torch.float64
    p=torch.full((n,2),.5,dtype=dtype)
    p[0,1]=0.
    z=SimpleNamespace(t=p,err=torch.zeros(n,2,2,dtype=dtype),seen=torch.ones(n,2,dtype=dtype),
                      spread=torch.zeros(n,2,dtype=dtype))
    z.err[2,0]=torch.tensor([.06,.08],dtype=dtype)
    z.err[4,1]=torch.tensor([.12,.16],dtype=dtype)
    z.spread[0,1]=2.
    z.spread[2:6,0]=torch.tensor([.05,.225,.10,.31],dtype=dtype)
    z.seen[1,0]=0.
    cfg=PREVIEWS['common']
    plan=faster(cfg,z,torch.arange(n),'fixed')
    assert np.allclose(permit(z),[1.,1.,1.,.5,2/3,0.,1.,1.])
    assert reference(cfg,plan,z,Variant()) is plan
    other=reference(cfg,plan,z,Variant(factor=1.75))
    live=np.array([0,0,1,1,1,1,0,0])
    assert np.allclose(other.boost,cfg.boost+.28*1.75*live)
    result=reference(cfg,plan,z,Variant(factor=1.75,guard=True))
    assert np.allclose(result.boost,cfg.boost+.28*1.75*live*permit(z))
    assert np.allclose(result.speed,cfg.speed+.85*1.75*live*permit(z))
    for _ in range(10):
        last=permit(z)
        z.spread.add_(.02)
        assert np.all(permit(z)<=last)
    print('Hold, full and partial boost, time validity, missing tracks and finish switch passed.')
if __name__=='__main__':test()
