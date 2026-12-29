"""Old pilot weights. Never choose on a held race."""
import csv,time
import numpy as np
import torch
from fleet import Fleet
from pilot import load_world,weights
from feedback import hits
from branches.test_lookahead import load_pilot
from branches.warm import SCREENS
from branches.track import PREVIEWS
from bounded.development import score,COLS
from .observer import Filter
from .pilot import readout
from .seal import DIR
from .finish import race

@torch.no_grad()
def main(filename,names):
    torch.set_num_threads(1)
    raw=load_world(weights(62))
    net=load_pilot()
    sim=Fleet()
    model=readout('trial','shared',62)
    header=['pace','course','speed','gap',*COLS,'offered','used','elapsed']
    start=time.perf_counter()
    with (DIR/'trial'/(filename+'.csv')).open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        for name in names:
            results=[]
            for b,v,g in SCREENS:
                w=Filter(raw,model)
                meta,info=race(sim,w,net,b,v,g,PREVIEWS['common'],18.,pace=name)
                values=score(meta,hits(sim))
                writer.writerow([name,b,v,g,*values,*info,time.perf_counter()-start])
                f.flush()
                results.append([*values,*info])
            totals=np.array(results).sum(0)
            print(name,int(totals[1]),round(totals[6]/totals[1],5),
                  round(min(t[8] for t in results),4),int(totals[11]),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    import sys
    assert sys.argv[1].isalnum()
    main(sys.argv[1],sys.argv[2:])
