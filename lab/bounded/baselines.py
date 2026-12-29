"""Run the *unchanged* original competitors on follow-up courses.

Each factory returns a callable accepting simulator and scenario. Each
returns only the final scores. Keep course information out of the policy.
"""
from pathlib import Path
import csv
import ctypes as C
import numpy as np
import torch
from course import starts
from pilot import fly,load_world,weights,N,actor
from racer import components,deploy

ORIGINAL={'previous':'refined','previousbptt':'rankmotion','previousppo':'rankppo'}
RAW={'jointactor':'refined','bpttactor':'awaremotion','ppoactor':'awareppo'}
OTHERS=(*ORIGINAL,*RAW,'mpc','reliable','dreamer')

def upstream(seed,cpu=False):
    import dreamer
    from dreamer import internal
    folder=Path('bounded')/'runtime'/f'dreamer-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    teacher=actor().eval()
    with torch.no_grad():
        teacher.skip.bias[0]=.075
        teacher.skip.weight[0]=torch.tensor([-.11,-.1])
    agent=dreamer.make(seed,folder.resolve(),cpu)
    w=load_world(weights(seed))
    with np.load(f'dreamer-{seed}/policy.npz',allow_pickle=False) as f:
        restored=internal.device_put(dict(f),agent.policy_mirrored)
    def execute(sim,b,v,g):
        return dreamer.race(sim,w,teacher,agent,restored,b,starts(b),g,v)
    return execute

def build(role,seed,cpu=False):
    if role=='dreamer':return upstream(seed,cpu)
    if role in ('mpc','reliable'):
        from mpc import fly_mpc
        with open('mpc-validation.csv') as f:grid=list(csv.DictReader(f))
        assert len(grid)==18
        row=min(grid,key=lambda r:float(r['objective']) if role=='mpc' else (-int(r['fast']),float(r['objective'])))
        values=[float(row[k]) for k in ('speed','effort','look','lag','bend')]
        w=load_world(weights(seed))
        def mpc(sim,b,v,g):
            fly_mpc(sim,w,b,starts(b),v,values,g)
            return sim.meta.copy()
        return mpc
    assert role in (*ORIGINAL,*RAW)
    mode={**ORIGINAL,**RAW}[role]
    w,net,p=components(mode,seed)
    def execute(sim,b,v,g):
        sim.lib.set_gate_speed(C.c_double(v))
        args=(sim,w,net,b,.12,starts(b),np.full(N,g))
        if role in RAW:return fly(*args)[0]
        return deploy(*args,p,mode=mode)[0]
    return execute
