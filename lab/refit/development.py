"""Development flights. Substitute an observer holding the complete policy fixed."""
import csv
import time
import numpy as np
import torch
from bounded.telemetry import collect
from bounded.development import COLS,score
from crossgate.policy import Pilot
from crossgate.platforms import inputs,reference
from crossgate.options import FAMILIES
from feedback import hits
from fleet import Fleet
from .pilot import pilot
from .layouts import DEVELOP,GRID,check
from .locks import DIR,verify

OPTIONS=('shared','history','learned')

def run():
    check()
    verify('diagnostic')
    torch.set_num_threads(1)
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    began=time.perf_counter()
    path=DIR/'development.csv'
    clock=path.with_suffix('.part')
    assert not path.exists()
    with clock.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['actor','observer','seed','base','speed','gap',*COLS,
                'offered','used','rms','lat','axial','vertical','seconds'])
        for arm in FAMILIES:
            for observer in OPTIONS:
                runner=pilot(Pilot(arm,observer,pace='fixed'),62)
                totals=[]
                for base,(speed,gap) in zip(DEVELOP,GRID,strict=True):
                    start=time.perf_counter()
                    meta,log=collect(sim,runner,base,speed,gap)
                    assert np.array_equal(meta,sim.meta) and np.isfinite(meta).all()
                    scoreline=score(meta,hits(sim))
                    if base==DEVELOP[0]:
                        assert np.array_equal(meta,runner(sim,base,speed,gap))
                    writer.writerow([arm,observer,62,base,speed,gap,*scoreline,
                        *runner.info,(log['changed']/log['steps'])**.5,
                        log['lat'],log['axial'],log['vertical'],time.perf_counter()-start])
                    f.flush()
                    totals.append(scoreline)
                t=np.array(totals).sum(0)
                print(arm,observer,'passes',int(t[2]),'finishes',int(t[1]),
                      'mean',round(t[6]/t[1],5),'within 10,20cm',int(t[11]),int(t[12]),
                      'seconds',round(time.perf_counter()-began,1),flush=True)
    clock.rename(path)

if __name__=='__main__':run()
