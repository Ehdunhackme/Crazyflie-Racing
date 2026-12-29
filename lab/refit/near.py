"""Replay validation outcomes before intervening in control. Never reads a test."""
from pathlib import Path
import csv,ctypes,time
import torch
import numpy as np
from fleet import Fleet
from feedback import hits
from bounded.development import score,COLS
from branches.lineage import fetch
from bounded.decide import selected
from branches.track import PREVIEWS
from crossgate.validation import TRIALS,groups
from crossgate.options import PROFILES
from crossgate.pilot import readout
from crossgate.platforms import inputs,reference
from crossgate.finish import race
from crossgate.observer import Filter,advance
from crossgate.policy import Pilot
from .locks import DIR
from .layouts import SEEDS
from course import starts
from pilot import physics
from branches.student import innovation
from branches.lookahead import rollout
from branches.train_data import Measurement
from .reserve import required

def pick():
    # All failed batches for the joint family on the earlier validation set.
    rows=[]
    for i,(m,p,s) in enumerate(groups()):
        if m!='joint':continue
        with Path(f'crossgate/chunks/{i:03d}.csv').open() as f:
            data=list(csv.DictReader(f))
        assert len(data)==len(TRIALS) and s in SEEDS and p in PROFILES
        for r,t in zip(data,TRIALS,strict=True):
            assert (m,p,s)==(r['mode'],r['candidate'],int(r['seed']))
            assert t==(int(r['base']),float(r['speed']),int(r['gap']))
            if int(r['miss']):rows.append((p,s,*t,r))
    return rows

def replay(sim,case,write):
    p,seed,b,v,gap,r=case
    spec=Pilot('joint',**PROFILES[p])
    raw,net=fetch(spec.actor,seed,selected('branches/choices.json',spec.actor))
    head=readout('trained','shared',seed)
    logs=[]
    bias=None
    preds=None
    context=[]
    def save(t,x,a,chosen):
        nonlocal bias,preds
        assert t==len(logs)
        bias=innovation(bias if t else x.previous,x.state,preds)
        preds=physics(x.state,a,sim.lib)
        # A small copy of what the nominal preview used. No gate labels.
        context.append((x.state.clone(),x.gates.clone(),x.count.clone(),
                        x.previous.clone(),x.history[:,:,:1].clone(),
                        x.all_counts.clone(),x.passed.clone(),bias.clone()))
        logs.append((x.state[:,:10].clone(),x.history[:,:,:8].clone(),x.history[:,:,-2:].clone(),
                     x.all_counts.clone(),x.passed.clone(),a.clone()))
    m,_=race(sim,Filter(raw,head),net,b,v,gap,PREVIEWS[spec.profile],spec.weight,
             collect=save,pace=spec.pace)
    crossing=hits(sim)
    assert np.array_equal(np.array(score(m,crossing)),np.array([float(r[c]) for c in COLS]))
    now=torch.empty((128,8,3))
    for i in np.flatnonzero(m[:,1]==3):
        j=int(m[i,2])
        gt,ey,ez,rad,margin=crossing[i,j]
        tick=int(round(float(m[i,3])*200.))/200.
        assert -1.e-8<=tick-gt<=.00501
        sim.lib.future_labels(ctypes.c_double(gt-tick),ctypes.c_void_p(now.data_ptr()))
        xyz=now[i,j].clone()
        cut=starts(b)[i]
        last=int(np.ceil(tick*10.-1.e-6))-1
        first=max(0,last-25)
        subset=context[first:last+1]
        items=[torch.stack([row[id][i] for row in subset]) for id in range(8)]
        x=Measurement(*items[:4],None,*items[4:7])
        tape=rollout(sim.lib,raw,net,x,items[7],PREVIEWS[spec.profile])
        metrics=np.stack([required(tape,k) for k in (0,2,4,6)]+[required(tape,0,0.)],axis=1)
        assert np.isfinite(metrics).all() and np.diff(metrics[:,:4],axis=1).min()>-1e-5
        for t in range(first,last+1):
            x,h,status,count,k,a=logs[t]
            d=gt-t*.1
            assert d>0
            estimate=advance(h[i,j],torch.tensor([d]))[:3]
            offset=estimate-xyz
            state=status[i,j]
            n=int(count[i,j])
            assert bool(n)==(state[0].item()>.5)
            write([p,seed,b,i,b+7211*i,v,gap,cut,j+1,gt,rad,margin,ey,ez,t,
                int(k[i]),n,round(state[1].item()*10) if n else -1,*x[i,:3].tolist(),
                *x[i,7:].tolist(),*a[i].tolist(),*xyz.tolist(),
                *(offset.tolist() if n else ['']*3),*tape.t[t-first].tolist(),
                *tape.spread[t-first].tolist(),*metrics[t-first].tolist()])

def main():
    torch.set_num_threads(1)
    cases=pick()
    print(len(cases),'failed validation batches',flush=True)
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    begin=time.perf_counter()
    path=DIR/'approach.csv'
    tmp=path.with_suffix('.part')
    assert not path.exists()
    with tmp.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('profile seed block lane course speed gap cut gate time radius clearance ey ez frame passed n age x y z vx vy vz ux uy uz X Y Z dx dy dz t1 t2 q1 q2 r0 r2 r4 r6 plain'.split())
        for i,case in enumerate(cases):
            replay(sim,case,w.writerow)
            print(i+1,*case[:3],round(time.perf_counter()-begin,2),flush=True)
            f.flush()
    tmp.rename(path)
if __name__=='__main__':main()
