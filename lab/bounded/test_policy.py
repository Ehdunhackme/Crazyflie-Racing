"""Replay controls and check causality without touching final layouts."""
import numpy as np
import torch
from .development import METHODS,components,Fleet,Controller,FAST,params,prior
from .split import DEV,starts
from pilot import C,weights,load_world,N
from feedback import hits

def test():
    base=DEV[-1]
    first=starts(base)
    sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    w,net,p=components('refined',62)
    p=params(prior('refined',62))
    class Restricted:
        # Changing stale positions and velocities cannot affect the filter.
        # Access to the simulator's ground truth must raise in this test.
        def __init__(self,tamper):self.tamper=tamper
        @property
        def lib(self):return sim.lib
        @property
        def meta(self):return sim.meta
        def dump(self,labels=False):
            assert not labels
            x=sim.dump()
            if self.tamper:
                m=x[:,17:].view(N,8,6)
                m[:,:,:5].masked_fill_((m[:,:,5:]==0),1000.)
            return x
        sensor=staticmethod(sim.sensor)
        reset=staticmethod(sim.reset)
        advance=staticmethod(sim.advance)
        window=staticmethod(sim.window)
    def run(start,duration,tamper):
        q=Controller(w,net,p,FAST)
        record=[]
        def sample(t,s,g,k,live,u):
            assert torch.isfinite(u).all() and u.abs().max()<=1+1.e-6
            record.append(u.clone())
        meta=q.race(Restricted(tamper),base,start,np.full(N,duration),sample)
        return meta,hits(sim),torch.stack(record)
    a,h,tape=run(first,16,False)
    b,j,commands=run(first,16,True)
    assert np.array_equal(a,b) and np.array_equal(h,j) and torch.equal(tape,commands)
    c,k,u=run(first,20,False)
    # 12% background drops are shared. A future change in the time at which
    # the camera will return may not alter a preceding decision.
    length=min(len(tape),len(u))
    same=torch.arange(length)[:,None]<torch.from_numpy(first+16)[None,:]
    # With staggered openings the packed GRU multiply changes dimensions
    # after the first return in *any* lane. Check bit identity separately,
    # keeping the entire packed batch matched until the intervention.
    drift=float(torch.max(torch.abs(tape[:length][same]-u[:length][same])))
    assert drift<.001
    for t in (35,45,55):
        spans=np.where(first<t,np.minimum(20,t-first),20)
        _,_,probe=run(first,spans,False)
        assert torch.equal(u[:t],probe[:t])
        assert (u[t:t+8]!=probe[t:t+8]).any()
    diverged=torch.max(torch.abs(tape[:length]-u[:length]),dim=2).values>1e-4
    assert diverged.any()
    print('identical stale-input trials',len(a),'paired prefix decisions',int(same.sum()),'max drift',drift,
          'changed after return',int(diverged.sum()))
if __name__=='__main__':test()
