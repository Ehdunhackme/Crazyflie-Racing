"""Validation of a copied runner, only on previously used development data."""
from pathlib import Path
import argparse,hashlib,json,time
import torch,numpy as np
from .lock import sha
from .race import check_manifest
from .telemetry import collect
from .split import DEV,starts
from .baselines import OTHERS,build
from pilot import Fleet,N,C

def inspect(modes,cpu):
    torch.set_num_threads(1)
    sim=Fleet()
    seed=62
    b=DEV[0]
    marker=Path('bounded/confirmation.json')
    spec=json.loads(marker.read_text())
    modes=modes or [m for m in spec['policies'] if m!='dreamer']
    initial=[]
    for v in (1.,1.5,2.):
        sim.lib.set_gate_speed(C.c_double(v))
        sim.sensor(1,.12)
        sim.window(starts(b),np.full(N,16))
        sim.reset(b,1.)
        state,gates=sim.dump(True)
        for a in (state,gates):initial.append(a.numpy().tobytes())
    print('Binary',sha(sim.lib._name),'initial',hashlib.sha256(b''.join(initial)).hexdigest(),flush=True)
    for mode in modes:
        then=time.perf_counter()
        check_manifest(mode,seed)
        if mode in OTHERS:pilot=build(mode,seed,cpu)
        else:
            from .decide import controller
            pilot=controller(mode,seed)
        info=pilot(sim,b,2.,16)
        assert np.array_equal(sim.meta,info) and (info[:,1]>0).all() and np.isfinite(info).all()
        after=time.perf_counter()
        again,stats=collect(sim,pilot,b,2.,16)
        assert stats["decisions"]==int(np.ceil(info[:,3]*10.-1.e-4).sum())
        assert np.array_equal(again,info),(mode,np.max(np.abs(again-info)))
        print(mode,int(info[:,2].sum()),round(after-then,3),round(time.perf_counter()-after,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',nargs='*')
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    inspect(args.mode,args.cpu)
