"""One full pilot using the formal weights. Six unused development blocks."""
import csv,time
import torch
import numpy as np
from fleet import Fleet
from feedback import hits
from bounded.development import score,COLS
from bounded.telemetry import collect
from .layouts import DEVELOP,GRID,check
from .seal import verify,DIR
from .policy import Pilot,pilot

def run():
    check()
    verify('diagnostic')
    torch.set_num_threads(1)
    sim=Fleet()
    from .platforms import inputs,reference
    if not (DIR/'origin.json').is_file():assert inputs(sim)==reference()
    first=DEVELOP[0]
    args=(first,*GRID[0])
    original=pilot(Pilot('joint','original',weight=0.),62)
    from branches.track import PREVIEWS
    from branches.lookahead import race
    from branches.lineage import fetch
    from bounded.decide import selected
    from .stages import split_time
    w,net=fetch('joint',62,selected('branches/choices.json','joint'))
    ref=race(sim,w,net,*args,PREVIEWS['common'])
    assert np.array_equal(ref,original(sim,*args))
    print('Prior controller exactly reproduced, all lanes')
    start=time.perf_counter()
    with (DIR/'development.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['actor','pace','weight','base','v','gap',*COLS,'offered','used','seconds'])
        clocks={}
        for arm in ('joint','motion','policy'):
            for pace,weight in [('normal',18.),('mild',18.),('reserve',18.),('fixed',18.),('reserve',0.)]:
                test=pilot(Pilot(arm,pace=pace,weight=weight),62)
                totals=[]
                for base,(v,gap) in zip(DEVELOP,GRID,strict=True):
                    meta,logs=collect(sim,test,base,v,gap)
                    assert np.array_equal(meta,sim.meta) and np.isfinite(meta).all()
                    log=score(meta,hits(sim))
                    if base==first:
                        z=split_time(logs,meta)
                        ident=arm,pace
                        if weight==0:
                            assert np.array_equal(z[:,:6],clocks[ident][:,:6])
                        else:clocks[ident]=z
                        assert np.array_equal(meta,test(sim,base,v,gap))
                    writer.writerow([arm,pace,weight,base,v,gap,*log,*test.info,time.perf_counter()-start])
                    f.flush()
                    totals.append(log)
                t=np.array(totals).sum(0)
                print(arm,pace,weight,int(t[1]),round(t[6]/t[1],4),int(t[10]),int(t[11]),
                      round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':run()
