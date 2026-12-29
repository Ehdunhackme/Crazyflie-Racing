"""Check CPU runtime parity with repeated development flights. No score writes."""
from pathlib import Path
import argparse,hashlib,json,time,sys
import numpy as np,torch
from fleet import Fleet
from pilot import C
from bounded.telemetry import collect
from bounded.baselines import build
from bounded.decide import controller
from .seal import h
from .layouts import SEEDS,DEVELOP
from course import starts

def digest(sets):
    return hashlib.sha256(b''.join(np.ascontiguousarray(v).tobytes() for v in sets)).hexdigest()

def sample(sim):
    b=DEVELOP[0]
    raw=[]
    for v in (1.,1.5,2.):
        sim.lib.set_gate_speed(C.c_double(v))
        sim.sensor(1,.12)
        sim.window(starts(b),np.full(128,16))
        sim.reset(b,1.)
        x,g=sim.dump(True)
        raw.extend([x.numpy(),g.numpy()])
    import mujoco
    return dict(binary=h(sim.lib._name),mujoco=h(Path(mujoco.__file__).parent/'mujoco.dll') if sys.platform=='win32' else mujoco.__version__,
                initial=digest(raw),schedule=digest([starts(b) for b in DEVELOP]))

def main(args):
    torch.set_num_threads(1)
    sim=Fleet()
    info=sample(sim)
    record=dict(platform=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,inputs=info,runs={})
    print(record['platform'],record['torch'],record['numpy'],info['initial'][:16],flush=True)
    for name in args.modes:
        start=time.perf_counter()
        if name=='joint':fn=controller('joint',62)
        else:fn=build(name,62,cpu=True)
        if name=='dreamer':
            import dreamer,jax
            assert Path(dreamer.__file__).resolve()==Path('dreamer.py').resolve()
            assert jax.default_backend()=='cpu' and jax.__version__=='0.4.33'
            record.update(jax=jax.__version__,source=h('dreamer.py'))
        a=fn(sim,DEVELOP[0],2.,16)
        mid=time.perf_counter()
        b,log=collect(sim,fn,DEVELOP[0],2.,16)
        assert np.array_equal(a,b) and np.isfinite(b).all() and (b[:,1]>0).all()
        record['runs'][name]=dict(outcome=digest([a[:,1:4]]),state=digest([a]),finish=int((a[:,1]==1).sum()),
                gates=int(a[:,2].sum()),seconds=[mid-start,time.perf_counter()-mid],decisions=log['decisions'])
        print(name,record['runs'][name],flush=True)
    if args.output:
        with args.output.open('x',encoding='utf8') as f:json.dump(record,f,indent=1,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',choices=['joint','ppoactor','dreamer'],default=['joint','ppoactor'])
    p.add_argument('--output',type=Path)
    main(p.parse_args())
