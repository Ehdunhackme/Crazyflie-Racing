"""One-stream controller timing on a fixed development flight.

The replay contains noisy detector fits and inertial state before each tick.
All variants use the same previous applied command and state history. The
one-step prediction at the end uses the recorded command, so the next
innovation stays on that history. No simulated transition, disk read, image
rendering, circle fit or radio transfer is included in a timed section.
"""
from dataclasses import dataclass
from pathlib import Path
import csv,json,math,time
from types import SimpleNamespace
import numpy as np
import torch
from .decide import BOUNDED,make,selected
from .lock import verify
from .metrics import DIR
from .split import starts
from pilot import C,Fleet,weights,load_world,physics,W,N
from racer import components,deploy
from branches.lineage import fetch
from branches.student import innovation
from branches.train_data import measure,State
from branches.lookahead import act,Preview

SEED=62

@torch.no_grad()
def collect_input(sim):
    w,a,p=components('refined',SEED)
    base=1140000000
    sim.lib.set_gate_speed(C.c_double(2.))
    seq=[]
    def record(t,s,g,u,k,live,command):
        if not live[0] or t>=78:return
        obs=sim.dump()
        assert torch.equal(obs[:,:17],s)
        seq.append((obs.clone(),u.clone(),k.clone(),command.clone()))
    deploy(sim,w,a,base,.12,starts(base),np.full(N,16),p,mode='refined',callback=record)
    assert len(seq)>40
    return seq

def method(role,lib,n):
    if role in BOUNDED:
        base=BOUNDED[role]
        profile=selected('bounded/choices.json',base)
        model=make(base,SEED,profile)
        model.params=model.params[:n]
        def run(x,bias):
            g=model.goal.aim(x.gates,x.history,x.passed,x.state,x.all_counts,base=model.geometry)
            return model.action(lib,x.state,g,x.previous,x.passed,bias,x.all_counts)
        return model.world,run
    code=role.removeprefix('preview')
    label=selected('branches/choices.json',code)
    w,net=fetch(code,SEED,label)
    if role.startswith('preview'):
        cfg=Preview(**json.loads(Path('branches/preview.json').read_text())['active'][role])
        return w,lambda x,bias:act(lib,w,net,x,bias,cfg)[0]
    return w,lambda x,bias:net.sample(x,bias)[0]

@torch.no_grad()
def trial(lib,n,pipeline,tape):
    world,run=pipeline
    hidden=torch.zeros(n,8,W)
    count=torch.zeros(n,10,dtype=torch.long)
    before=None
    drift=torch.zeros(n,3)
    trace=[]
    for obs,u,k,applied in tape:
        replay=SimpleNamespace(dump=lambda:obs[:n])
        state=State(hidden,count,k[:n],u[:n])
        saved=applied[:n]
        t0=time.perf_counter_ns()
        x=measure(replay,world,state)
        drift=innovation(drift,x.state,before)
        t1=time.perf_counter_ns()
        proposed=run(x,drift)
        before=physics(x.state,saved,lib)
        t2=time.perf_counter_ns()
        hidden,count=x.history,x.all_counts
        trace.append((1.e-6*(t1-t0),1.e-6*(t2-t0),proposed[0].clone()))
    return trace

def run():
    torch.set_num_threads(1)
    spec=verify('confirmation')
    roles=['joint','boxjoint']
    if 'previewjoint' in spec['policies']:roles.append('previewjoint')
    sim=Fleet()
    seq=collect_input(sim)
    pipelines={}
    outputs={}
    for role in roles:
        ref=trial(sim.lib,N,method(role,sim.lib,N),seq)
        outputs[role]=torch.stack([p[-1] for p in ref])
        pipelines[role]=method(role,sim.lib,1)
        trial(sim.lib,1,pipelines[role],seq)
    stats={}
    repeats=6
    with (DIR/'latency.csv').open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['method','repeat','tick','observer_ms','total_ms','command_gap'])
        for j in range(repeats):
            order=roles[j%len(roles):]+roles[:j%len(roles)]
            for role in order:
                report=trial(sim.lib,1,pipelines[role],seq)
                for k,(eye,dt,q) in enumerate(report):
                    gap=float((outputs[role][k]-q).abs().max())
                    assert math.isfinite(gap) and math.isfinite(dt)
                    wr.writerow([role,j,k,eye,dt,gap])
                    stats.setdefault(role,[]).append([eye,dt,gap])
                f.flush()
    summary={}
    for role,rows in stats.items():
        x=np.asarray(rows)
        assert len(x)==len(seq)*repeats
        summary[role]=dict(ticks=len(x),frames=len(seq),maxGap=float(x[:,2].max()),
                  observer=np.percentile(x[:,0],[50,95,99]).tolist(),ms=np.percentile(x[:,1],[50,95,99]).tolist(),
                  over=int((x[:,1]>=100).sum()))
        print(role,summary[role])
    (DIR/'latency.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':run()
