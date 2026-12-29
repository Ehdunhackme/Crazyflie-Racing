"""Assess the speed request on known difficult batches and unfiltered development."""
from dataclasses import replace
import csv,json
import torch
from fleet import Fleet
from crossgate.platforms import inputs,reference
from .layouts import DEVELOP,GRID
from .locks import DIR,verify
from .screen_recovery import BASE,compare

EASE=replace(BASE,stale_only=True)
MODERATE=replace(EASE,lag=-1,factor=1.25,stale_only=False)
CHECKED=replace(MODERATE,factor=1.75,guard=True)
PROPOSALS=dict(
    stale=EASE,
    moderate=MODERATE,
    limited=CHECKED,
    smooth=replace(EASE,factor=1.25),
    guarded=replace(EASE,factor=1.75,guard=True)
)

def run():
    torch.set_num_threads(1)
    verify('diagnostic')
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    compare(sim,PROPOSALS,PROPOSALS,DIR/'optional')
    other={'plain':replace(BASE,lag=-1),**PROPOSALS}
    batches=[(62,b,v,g) for b,(v,g) in zip(DEVELOP,GRID,strict=True)]
    compare(sim,other,other,DIR/'uniform',batches)
    with (DIR/'development.csv').open() as f:
        old=[r for r in csv.DictReader(f) if r['actor']=='joint' and r['observer']=='learned']
    with (DIR/'uniform'/'plain.csv').open() as f:
        new=list(csv.DictReader(f))
    for a,b in zip(new,old,strict=True):
        for key in a.keys()&b.keys():
            assert float(a[key])==float(b[key]),(key,a[key],b[key])
    print('All unmodified development batches reproduced.')

if __name__=='__main__':run()
