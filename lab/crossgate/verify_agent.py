"""One development seed. Validate the wrapper on every grid cell without touching TEST."""
from pathlib import Path
import json,time,torch
import numpy as np
from fleet import Fleet
from bounded.telemetry import collect
from .engine import digest,sample
from .platforms import inputs,backend,reference
from .policy import make
from .layouts import DEVELOP,GRID
from .seal import DIR

def main():
    torch.set_num_threads(1)
    sim=Fleet()
    meta=backend()
    assert inputs(sim)==reference()
    start=time.perf_counter()
    assert sample(sim)==meta['portable']['inputs']
    fn=make({'earlier':'dreamer'},62)
    assert all(meta['deps'][k]==v for k,v in fn.jaxVersions.items())
    notes=[]
    for v,g in GRID:
        tick=time.perf_counter()
        a,log=collect(sim,fn,DEVELOP[0],v,g)
        assert np.isfinite(a).all() and np.array_equal(sim.meta,a)
        if (v,g)==(2.,16):
            assert digest([a])==meta['portable']['runs']['dreamer']['state']
        assert np.all(a[:,1]>0)
        notes.append(dict(speed=v,gap=g,decisions=log['decisions'],elapsed=time.perf_counter()-tick))
    result=dict(fit=62,base=DEVELOP[0],total=time.perf_counter()-start,versions=fn.jaxVersions,
                setup=inputs(sim),records=notes)
    with (DIR/'agent-check.json').open('x',encoding='utf8') as f:json.dump(result,f,allow_nan=False,indent=1)
    print('Agent parity and',len(notes),'cells verified in',result['total'],'s')

if __name__=='__main__':main()
