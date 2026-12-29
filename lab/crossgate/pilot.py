"""Small decision tests. Reuse earlier pilot blocks and an earlier pilot actor."""
import argparse,csv,time
from pathlib import Path
import numpy as np
import torch
from fleet import Fleet
from pilot import load_world,weights
from feedback import hits
from branches.test_lookahead import load_pilot
from branches.warm import SCREENS
from branches.track import PREVIEWS
from bounded.development import score,COLS
from .observer import Filter,CourseReadout
from .fit import ROOT
from .finish import race

def readout(where,kind,seed):
    if kind=='original':return None
    name='shared' if kind=='masked' else kind
    state=torch.load(ROOT/where/f'{name}-{seed}'/'weights.pt',map_location='cpu',weights_only=True)
    m=CourseReadout(range_fit=state['delta.0.weight'].shape[1]>342)
    m.load_state_dict(state)
    return m.requires_grad_(False).eval()

def check_reference(name,values,b,v,t):
    # Check the flight counts and sum of times in the pre-existing pilot.
    fname='lens' if name in ('both','lens') else 'room'
    with Path(f'branches/pilot/preview-{fname}-4.csv').open() as f:
        r,=[r for r in csv.DictReader(f) if r['name']==name and int(r['base'])==b]
    assert float(r['speed'])==v and int(r['gap'])==t
    for key,x in zip(COLS,values,strict=True):
        assert abs(x-float(r[key]))<1.e-9,(key,x,r[key])

@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    raw=load_world(weights(62))
    net=load_pilot()
    sim=Fleet()
    start=time.perf_counter()
    header=['observer','preview','weight','course','speed','gap',*COLS,'offered','used','elapsed']
    with (ROOT/a.folder/(a.name+'.csv')).open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        for mode in a.observers:
            model=readout(a.folder,mode,62)
            for strength in a.weights:
                results=[]
                for b,v,g in SCREENS[:a.count]:
                    w=raw if model is None else Filter(raw,model,mode=='masked')
                    m,stats=race(sim,w,net,b,v,g,PREVIEWS[a.profile],strength)
                    values=score(m,hits(sim))
                    if mode=='original' and strength==0.:check_reference(a.profile,values,b,v,g)
                    writer.writerow([mode,a.profile,strength,b,v,g,*values,*stats,time.perf_counter()-start])
                    f.flush()
                    results.append([*values,*stats])
                r=np.array(results).sum(0)
                low=min(t[8] for t in results)
                print(mode,strength,int(r[1]),int(r[2]),round(r[6]/r[1],5),
                      round(low,4),int(r[11]),int(r[13]),int(r[14]),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('name')
    parser.add_argument('--profile',choices=['common','both','fast'],default='common')
    parser.add_argument('--observers',nargs='+',choices=['original','isolated','shared','masked'],
                        default=['original','shared'])
    parser.add_argument('--weights',type=float,nargs='+',default=[0.,9.])
    parser.add_argument('--count',type=int,default=1,choices=range(1,6))
    a=parser.parse_args()
    assert a.folder.isalnum() and a.name.isalnum()
    main(a)
