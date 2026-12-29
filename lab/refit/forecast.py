"""Compare changes to the observer on identical pre-blackout observations."""
import csv,time,sys
from pathlib import Path
import numpy as np
import torch
from pilot import observe_world,C,load_world,weights
from world import W
from fleet import Fleet
from course import starts
from bounded.decide import selected
from branches.lineage import fetch
from crossgate.observer import Filter,advance
from crossgate.pilot import readout
from .layouts import DIAGNOSTIC,SEEDS,DEVELOP
from .locks import verify,DIR
from crossgate.forecast import truth_after_prediction
from .stream import Refine,load_gain

TICKS=(0,5,10,16,20)
METHODS=('original','shared','history','learned')
COLS=['seed','course','speed','cut','slot','gate','status','sightings','age']
RAW=[f'{m}_{q}_{tick}' for m in METHODS for q in ('xyz','arrival') for tick in TICKS]

@torch.no_grad()
def queries(sim,base,speed,student,gru,shared,gain):
    # The unmodified joint policy alone generates the camera sequence.
    cut=torch.as_tensor(starts(base))-1
    end=int(cut.max())
    frames=[]
    valid=torch.zeros(128,dtype=torch.bool)
    nxt=torch.zeros(128,dtype=torch.long)
    n=torch.zeros(128,2,dtype=torch.long)
    original=torch.zeros(128,2,W)
    def collect(t,x,a,ref,z,bias):
        if t>end:return
        frames.append(sim.dump())
        lane=cut==t
        valid[lane]=torch.as_tensor(sim.meta[:,1]==0)[lane]
        nxt[lane]=x.passed[lane]
        n[lane]=x.count[lane]
        original[lane]=x.gates[lane]
    student.race(sim,gru,base,speed,16,collect)
    assert len(frames)==end+1
    phase=nxt[:,None]+torch.arange(2)[None,:]
    ok=valid[:,None]&(phase<8)&(n>0)
    states={'original':original[:,:,:8]}
    for name,model in [('shared',Filter(gru,shared)),('history',Refine(gru,shared,None)),
                       ('learned',Refine(gru,shared,gain))]:
        check=model if name=='shared' else model.filter
        h=torch.zeros(128,8,W)
        z=torch.zeros(128,2,8)
        for i,obs in enumerate(frames):
            h=observe_world(model,h,obs)
            row,slot=torch.where((cut[:,None]==i)&ok)
            gate=phase[row,slot]
            assert torch.equal(check.raw[row,gate],original[row,slot])
            assert torch.equal(check.count[row,gate],n[row,slot])
            z[row,slot]=h[row,gate,:8]
        states[name]=z
    when=.10*torch.tensor(TICKS,dtype=torch.double).view(1,-1,1)
    forecasts={key:advance(value[ok].double()[:,None],when)[:,:,:3] for key,value in states.items()}
    labels,tolerance=truth_after_prediction(sim,base)
    lane,slot=torch.where(ok)
    onset=.1*cut[lane,None,None].double()
    actual=labels[lane,phase[lane,slot]][:,None]
    truth=advance(actual,onset+when)[:,:,:3]
    errors=[]
    for key in METHODS:
        pred=forecasts[key]
        plane=advance(actual,onset+when-(pred[:,:,:1]-truth[:,:,:1])/3.8)[:,:,1:3]
        errors.extend([(pred-truth).norm(dim=-1),(pred[:,:,1:]-plane).norm(dim=-1)])
    flat=torch.cat(errors,1)
    assert flat.isfinite().all() and flat.shape==(len(lane),len(RAW))
    table=torch.full((128,2,len(RAW)),float('nan'),dtype=torch.double)
    table[ok]=flat
    items=[]
    for i in range(128):
        for j in range(2):
            gate=int(phase[i,j])+1
            status='ended' if not valid[i] else 'none' if gate>8 else 'seen' if n[i,j]>0 else 'unseen'
            vals=[round(r,8) for r in table[i,j].tolist()] if ok[i,j] else ['']*len(RAW)
            age=round(float(original[i,j,-1])*10) if ok[i,j] else -1
            items.append([base+7211*i,speed,int(cut[i]),j+1,gate,status,int(n[i,j]),age,*vals])
    return items,tolerance

def run():
    verify('diagnostic')
    folder=DIR/'forecast'
    folder.mkdir(exist_ok=True)
    sim=Fleet()
    for seed in SEEDS:
        dest=folder/f'{seed}.csv'
        if dest.exists():
            assert len(dest.read_text().splitlines())==1+256*len(DIAGNOSTIC)*2
            continue
        start=time.perf_counter()
        choice=selected('branches/choices.json','joint')
        gru,net=fetch('joint',seed,choice)
        shared=readout('trained','shared',seed)
        gain=load_gain('trained',seed)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow([*COLS,*RAW,'verification','elapsed'])
            for speed in (2.,0.):
                for b in DIAGNOSTIC:
                    rows,tol=queries(sim,b,speed,net,gru,shared,gain)
                    wall=time.perf_counter()-start
                    w.writerows([seed,*r,tol,wall] for r in rows)
                    f.flush()
        verify('diagnostic')
        tmp.rename(dest)
        print(seed,round(wall,3),flush=True)

def test():
    from branches.test_lookahead import load_pilot
    gru=load_world(weights(62))
    net=load_pilot()
    shared=readout('trained','shared',62)
    gain=load_gain('pilot',62)
    sim=Fleet()
    for speed in (2.,0.):
        rows,tol=queries(sim,DEVELOP[0],speed,net,gru,shared,gain)
        z=[r for r in rows if r[3]==2 and r[5]=='seen']
        assert len(rows)==256 and len(z)>80 and all(len(r)==len(COLS)-1+len(RAW) for r in z)
        print('verified',speed,len(z),'second gates, truth tolerance',tol)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]==['--test']:test()
    elif not sys.argv[1:]:run()
    else:raise SystemExit('expected [--test]')
