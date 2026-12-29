"""Matched development checks on the same earlier groups as screen_recovery."""
import torch
from dataclasses import replace
from fleet import Fleet
from crossgate.platforms import inputs,reference
from .locks import DIR,verify
from .screen_recovery import BASE,compare

PILOTS={
    'shared':replace(BASE,observer='shared'),
    'quicker':replace(BASE,observer='shared',factor=1.75),
    'conditional':replace(BASE,observer='shared',factor=1.75,stale_only=True),
    'updated':replace(BASE,factor=1.75,stale_only=True)
}

def run():
    torch.set_num_threads(1)
    verify('diagnostic')
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    compare(sim,list(PILOTS),PILOTS,DIR/'extra')
if __name__=='__main__':run()
