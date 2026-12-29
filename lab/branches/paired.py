"""Action-level probes in the training simulator.

Perturb exactly one command. The same deterministic feedback policy runs in
both branches after the pulse. No gate label is read until a branch ends.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from feedback import hits
from pilot import physics,C,N
from .student import innovation,Student
from .train_data import step,measure,reset_state

LENGTH=12
PERIOD=8
PULSE=.33

@dataclass
class Observation:
    raw:torch.Tensor
    gates:torch.Tensor
    count:torch.Tensor
    passed:torch.Tensor
    prev:torch.Tensor
    bias:torch.Tensor
    base:torch.Tensor
    inputs:torch.Tensor
    cmd:torch.Tensor
    delta:torch.Tensor
    target:torch.Tensor

    def select(self,key):
        return Observation(*(v[key] for v in vars(self).values()))

def merge(records):
    return Observation(*(torch.cat([getattr(r,name) for r in records]) for name in vars(records[0])))

def outcome(meta,h,t,*,progress=False,end_x=None,duration=LENGTH):
    # One loss if the flight fails. Give additional credit for a crossing
    # with at least 15 cm extra clearance. Count only newly visited gates.
    active=h[:,:,0]>.1*t+1.e-6
    margin=h[:,:,4]
    failed=meta[:,1]>=2
    near=((margin<.15)&active).sum(axis=1)
    # The original sensor and schedules are consumed normally. No truncation
    # bonus for reaching an extra plane just before the branch ends.
    charge=(np.clip(.32-margin,0.,.45)*active).sum(axis=1)
    penalty=failed.astype(float)+.20*near+charge
    if progress:
        # A narrow miss and a comfortable crossing both provide a target.
        # Fade the extra centering term at the end of a finite query to
        # avoid charging a full penalty for one extra late gate.
        left=(t+duration)*.1-h[:,:,0]
        weight=np.clip(left/.25,0.,1.)*active
        pressure=(weight*np.maximum(.55-margin,0.)**2).sum(axis=1)
        # A finish at 1.0 s in a 1.2 s query earns 0.2 s of progress at
        # a reference 4 m/s. A miss receives no terminal extension.
        tail=np.maximum((t+duration)*.1-meta[:,3],0.)*(meta[:,1]==1)
        advance=end_x+4.*tail
        penalty=penalty+2.*pressure-.38*advance
    return np.stack((failed,near,charge,penalty),axis=-1)

@torch.no_grad()
def branch(sim,w,student,x,u,bias,t,steps=LENGTH,progress=False):
    sim.restore()
    state=step(sim,x,u)
    previous=physics(x.state,u,sim.lib)
    count=int((sim.meta[:,3]>.1*t+1.e-5).sum())
    for j in range(1,min(steps,200-t)):
        alive=int((sim.meta[:,1]==0).sum())
        if not alive:break
        cur=measure(sim,w,state)
        bias=innovation(bias,cur.state,previous)
        act,_,_=student.sample(cur,bias)
        previous=physics(cur.state,act,sim.lib)
        state=step(sim,cur,act)
        count+=alive
    pos=sim.dump()[:,0].double().numpy() if progress else None
    return outcome(sim.meta,hits(sim),t,progress=progress,end_x=pos,duration=steps),count

@torch.no_grad()
def collect(sim,w,student,b,v,gap,rng,offset=0,pulse=PULSE,check=False,progress=False):
    assert 0<=offset<PERIOD
    sim.lib.set_gate_speed(C.c_double(v))
    state=reset_state(sim,b,gap)
    bias=state.previous.clone()
    predicted=None
    records=[]
    counters=dict(pairs=0,extra=0,flips=0,nearFlips=0,signal=0,clamped=0,identical=0)
    for t in range(200):
        x=measure(sim,w,state)
        bias=innovation(bias,x.state,predicted)
        a,base,z=student.sample(x,bias)
        live=sim.meta[:,1]==0
        if t%PERIOD==offset and t+LENGTH<=200:
            # A separate random direction in each active lane.
            eps=torch.from_numpy(rng.normal(size=(N,3)).astype('f'))
            right=student.output(x.state,a+pulse*eps)
            left=student.output(x.state,a-pulse*eps)
            sim.save()
            plus,nplus=branch(sim,w,student,x,right,bias,t,progress=progress)
            minus,nminus=branch(sim,w,student,x,left,bias,t,progress=progress)
            sim.restore()
            if check:
                assert torch.equal(sim.dump()[:,:17],x.state)
                if pulse==0:
                    assert np.array_equal(plus,minus) and nplus==nminus
            gap_score=torch.tensor(plus[:,3]-minus[:,3],dtype=torch.float32)
            counters['pairs']+=int(live.sum())
            counters['extra']+=nplus+nminus
            counters['flips']+=int((plus[live,0]!=minus[live,0]).sum())
            counters['nearFlips']+=int((plus[live,1]!=minus[live,1]).sum())
            counters['signal']+=int((gap_score[live].abs()>1.e-6).sum())
            counters['clamped']+=int((((right.abs()>=1.)|(left.abs()>=1.)).any(1))[live].sum())
            counters['identical']+=int((right[live]==left[live]).all(1).sum())
            sample=Observation(x.state,x.gates,x.count,x.passed,x.previous,bias,base,z,a,right-left,gap_score)
            records.append(sample.select(live))
        # Continue the original race, without applying either pulse.
        predicted=physics(x.state,a,sim.lib)
        state=step(sim,x,a)
        if sim.meta[:,1].all():break
    data=merge(records)
    assert counters['pairs']==len(data.inputs) and np.isfinite(sim.meta).all()
    assert all(torch.isfinite(q).all() for q in vars(data).values())
    return data,sim.meta.copy(),counters
