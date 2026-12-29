"""Compare the learned pace controller and its controls on a new user-chosen course."""
import argparse,json
from pathlib import Path
import torch
from fleet import Fleet
from bounded import capture
from bounded.player import page
from .controller import make
from .lock import DIR
from .show import NAMES

def read():
    if (DIR/'test.json').is_file():
        doc=json.loads((DIR/'test.json').read_text())
        return {k:doc['plans'][doc['aliases'][k]]['spec'] for k in NAMES if k!='dreamer'}
    return json.loads((DIR/'play.json').read_text())['settings']

def run():
    torch.set_num_threads(1)
    settings=read()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout',type=int,default=101)
    p.add_argument('--gap',type=float,default=1.6)
    p.add_argument('--speed',type=float,default=2.)
    p.add_argument('--seed',type=int,choices=range(62,67),default=62)
    p.add_argument('--modes',nargs='+',choices=list(settings),default=['pulse','motion','policy','old'])
    p.add_argument('--out',type=Path,default=Path('race.html'))
    a=p.parse_args()
    if a.out.suffix.lower()!='.html' or a.out.exists() or a.out.is_symlink():p.error('Specify a new .html file')
    if not (0<=a.layout<1000000 and .5<=a.speed<=2.5 and 0.<=a.gap<=4.):
        p.error('Use a layout from 0 to 999999, speed 0.5–2.5 m/s and a gap of 0–4 s.')
    span=round(10*a.gap)
    if abs(10*a.gap-span)>1.e-6:p.error('Set gap in tenths of a second')
    if len(a.modes)<2 or len({json.dumps(settings[k],sort_keys=True) for k in a.modes})!=len(a.modes):
        p.error('Pick at least two distinct configurations')
    b=1980000000+a.layout
    sim=Fleet()
    traces=[]
    prev=capture.LABELS.copy()
    try:
        capture.LABELS.update(NAMES)
        for mode in a.modes:
            fn=make(settings[mode],a.seed)
            clip=capture.record(sim,fn,mode,b,0,a.seed,a.speed,span)
            outcome=clip['motion'][-1]
            print(NAMES[mode],round(outcome[15]),'gates at',outcome[0],'s.',flush=True)
            traces.append(clip)
    finally:
        capture.LABELS.clear()
        capture.LABELS.update(prev)
    page(traces,a.out,'A scratch course generated locally. This flight is outside the test set.')
if __name__=='__main__':run()
