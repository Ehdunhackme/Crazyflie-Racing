"""One observer per flight. The same interface as the frozen policies."""
from dataclasses import dataclass
import json
from .pilot import readout
from .observer import Filter
from .finish import race
from branches.lineage import fetch,CONTROL,OPTIONS
from branches.track import PREVIEWS
from bounded.decide import selected,controller
from bounded.baselines import build,OTHERS

@dataclass(frozen=True)
class Pilot:
    actor:str
    observer:str='shared'
    profile:str='common'
    weight:float=18.
    pace:str='normal'

def pilot(spec,seed):
    arm=spec.actor
    assert arm in (*OPTIONS,*CONTROL)
    assert spec.observer in ('original','masked','shared','isolated')
    assert spec.profile in PREVIEWS and spec.profile!='one'
    assert spec.pace in ('normal','mild','fixed','reserve')
    label='fixed' if arm in CONTROL else selected('branches/choices.json',arm)
    raw,net=fetch(arm,seed,label)
    head=readout('trained',spec.observer,seed)
    def execute(sim,b,v,g):
        w=raw if head is None else Filter(raw,head,spec.observer=='masked')
        meta,info=race(sim,w,net,b,v,g,PREVIEWS[spec.profile],spec.weight,
                       pace=spec.pace)
        execute.info=info
        return meta
    return execute

def make(entry,seed):
    if 'actor' in entry:return pilot(Pilot(**entry),seed)
    role=entry['earlier']
    if role=='dreamer':
        from .platforms import ensure_source,jax_receipt
        ensure_source()
        fn=build(role,seed,cpu=True)
        fn.jaxVersions=jax_receipt()
        return fn
    return build(role,seed) if role in OTHERS else controller(role,seed)
