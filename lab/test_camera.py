"""Verify the blackout at the pixel, detection, observer and dynamics interfaces.

Replay the same command tape twice on development layouts. A masked camera
does not advance the random stream differently or change the physical state.
Inside the gap a stale numeric estimate is arbitrary as long as fresh is zero.
"""
from pilot import Fleet,N,W,load_world,observe_world
import ctypes as C
import numpy as np
import torch

BASE=1074000000
FIRST=4
SPAN=16
END=FIRST+SPAN
AFTER=3

@torch.no_grad()
def check():
    torch.set_num_threads(1)
    net=load_world()
    sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    sim.sensor(1,.12)
    tape=torch.zeros(END+AFTER,N,3)
    ref=[]

    for hidden in (False,True):
        sim.window(np.full(N,FIRST),np.full(N,SPAN*hidden))
        sim.reset(BASE,1.)
        state=torch.zeros(N,8,W)
        for j in range(END+AFTER):
            x=sim.dump()
            assert torch.isfinite(x).all()
            pixels=np.stack([sim.photo(i)[0] for i in range(N)])
            pred=observe_world(net,state,x)
            if not hidden:
                ref.append((x,pixels,pred))
            else:
                v,real,original=ref[j]
                assert torch.equal(x[:,:17],v[:,:17])
                if j<FIRST:
                    assert torch.equal(x,v) and torch.equal(pred,original)
                if FIRST<=j<END:
                    assert not pixels.any()
                    assert not x[:,22::6].any()
                    # Replace every stale 3D center and velocity. The exact
                    # same oscillator propagation must result, even across
                    # several gates and an entire batch of missing inputs.
                    fake=x.clone()
                    fake[:,17:].view(N,8,6)[:,:,:5].fill_(1000.)
                    assert torch.equal(pred,observe_world(net,state,fake))
                    assert torch.equal(pred,net.step(state))
                else:
                    assert np.array_equal(pixels,real)
            state=pred
            sim.advance(tape[j],False)
            assert not np.any(sim.meta[:,1])
    present=lambda frames:sum(np.any(img,axis=(1,2)).sum() for _,img,_ in frames)
    lost=present(ref[FIRST:END])
    restored=present(ref[END:])
    assert lost>0 and restored>0
    print(f'{N*SPAN} blank frames, {lost} otherwise nonempty. '
          f'{restored} nonempty frames after return. '
          f'Pixels outside gap, physical states and stale-input test agree.')

if __name__=='__main__':check()
