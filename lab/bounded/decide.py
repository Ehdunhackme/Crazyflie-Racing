"""Load the chosen settings, with no fitting on confirmation data."""
from pathlib import Path
import json
import ctypes as C
import numpy as np
from .candidates import make
from course import starts
from branches.lineage import fetch,OPTIONS,CONTROL
from branches.lookahead import Preview,race

BOUNDED={'boxjoint':'refined','boxmotion':'awaremotion','boxppo':'awareppo'}
def selected(path,method):
    r=json.loads(Path(path).read_text(encoding='utf-8'))['board'][method]
    assert r['ranking'][0]['candidate']==r['chosen']
    return r['chosen']

def controller(role,seed):
    if role in BOUNDED or role=='unbounded':
        base=BOUNDED.get(role,'refined')
        profile=selected('bounded/choices.json',base)
        policy=make(base,seed,profile,bounded=role!='unbounded')
        def execute(sim,b,v,q):
            sim.lib.set_gate_speed(C.c_double(v))
            return policy.race(sim,b,starts(b),np.full(128,q))
        return execute
    fixed=role.startswith('matched')
    preview=role.startswith('preview') or fixed
    arm=role.removeprefix('matched') if fixed else role.removeprefix('preview') if preview else ('joint' if role=='uncapped' else role)
    assert arm in (*OPTIONS,*CONTROL),arm
    label='fixed' if arm in CONTROL else selected('branches/choices.json',arm)
    w,net=fetch(arm,seed,label,cap=role!='uncapped')
    if preview:
        registry=json.loads(Path('branches/preview.json').read_text())['active']
        spec=registry['previewjoint' if fixed else role]
        cfg=Preview(**spec)
        return lambda sim,b,v,q:race(sim,w,net,b,v,q,cfg)
    return lambda sim,b,v,q:net.race(sim,w,b,v,q)
