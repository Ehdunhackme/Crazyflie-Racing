"""Single-stream replay on the same development frames as bounded.latency.

Input is a sensor fit, not a camera frame. This excludes the renderer,
detector, simulation, file IO and communication. No flight is scored here.
"""
from pathlib import Path
from dataclasses import replace
import csv,json
import torch,numpy as np
from fleet import Fleet
from bounded.latency import trial,collect_input,SEED,N
from bounded.decide import selected
from branches.lineage import fetch
from branches.track import PREVIEWS
from .finish import action
from .observer import Filter
from .pilot import readout
from .policy import Pilot
from .seal import DIR,verify

def trace(lib,spec,seq,where='trained'):
    raw,net=fetch('joint',SEED,selected('branches/choices.json','joint'))
    head=readout(where,spec.observer,SEED)
    cfg=PREVIEWS[spec.profile]
    def time(n):
        # Always use an empty state. Do not carry tracks between trials.
        w=raw if head is None else Filter(raw,head,masked=spec.observer=='masked')
        def control(x,bias):
            return action(lib,w,net,x,bias,cfg,spec.weight,spec.pace)[0]
        return trial(lib,n,(w,control),seq)
    return time

def run(test=False):
    torch.set_num_threads(1)
    sim=Fleet()
    seq=collect_input(sim)
    if test:
        # The actuator and observer profiles on a pilot weight only.
        spec=Pilot('joint',pace='reserve')
        call=trace(sim.lib,spec,seq,'trial')
        a,b=call(1),call(N)
        d=max(float((x[2]-y[2]).abs().max()) for x,y in zip(a,b,strict=True))
        assert np.isfinite(d)
        print(len(seq),'ticks',d,'batch discrepancy, median',np.median([x[1] for x in a]))
        return
    lock=verify('test')
    spec=Pilot(**lock['plans'][lock['main']]['spec'])
    profiles=dict(shared=spec,original=replace(spec,observer='original'),noend=replace(spec,weight=0.))
    runners={k:trace(sim.lib,p,seq) for k,p in profiles.items()}
    references={}
    for key,runner in runners.items():
        references[key]=torch.stack([q[2] for q in runner(N)])
        runner(1)
    levels=[50,95,99]
    rows={k:[] for k in profiles}
    with (DIR/'latency.csv').open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['role','repeat','tick','gates','observer_ms','total_ms','gap'])
        for j in range(6):
            order=list(profiles)
            start=j%len(order)
            for key in order[start:]+order[:start]:
                for i,(eye,ms,u) in enumerate(runners[key](1)):
                    d=float((references[key][i]-u).abs().max())
                    assert np.isfinite([eye,ms,d]).all()
                    k=int(seq[i][2][0])
                    wr.writerow([key,j,i,k,eye,ms,d])
                    rows[key].append([eye,ms,d,k])
    def stats(x):
        return dict(observer=np.percentile(x[:,0],levels).tolist(),ms=np.percentile(x[:,1],levels).tolist(),
            maxGap=float(x[:,2].max()),over=int((x[:,1]>=100).sum()),n=len(x))
    out={}
    for key,tape in rows.items():
        x=np.array(tape)
        assert len(x)==len(seq)*6
        out[key]=stats(x)
        late=x[:,3]>=6
        out[key].update(through6=stats(x[~late]),last2=stats(x[late]) if late.any() else None)
        print(key,out[key]['n'],out[key]['ms'],out[key]['over'],out[key]['maxGap'])
    (DIR/'latency.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')

if __name__=='__main__':
    import sys
    run('--test' in sys.argv)
