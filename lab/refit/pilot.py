"""Substitute the new estimate in the existing closed-loop controller."""
from crossgate.policy import pilot as old
from crossgate.finish import race
from crossgate.pilot import readout
from bounded.decide import selected
from branches.lineage import fetch,CONTROL
from branches.track import PREVIEWS
from .stream import Refine,load_gain

def pilot(spec,seed,series='trained'):
    if spec.observer not in ('learned','history'):return old(spec,seed)
    arm=spec.actor
    label='fixed' if arm in CONTROL else selected('branches/choices.json',arm)
    raw,net=fetch(arm,seed,label)
    head=readout('trained','shared',seed)
    gain=load_gain(series,seed) if spec.observer=='learned' else None
    def execute(sim,b,v,g):
        w=Refine(raw,head,gain)
        scores,info=race(sim,w,net,b,v,g,PREVIEWS[spec.profile],spec.weight,pace=spec.pace)
        execute.info=info
        return scores
    return execute
