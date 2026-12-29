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
from .lock import DIR,verify
from refit.recovery import estimator
from refit.validation import policy
from .controller import Option,Controller,load

def trace(lib,spec,seq):
    base=policy(spec.actor,spec.source)
    start,net=estimator(base,SEED)
    value=load(spec,SEED)
    def time(n):
        w=start()
        pilot=Controller(lib,spec,base,net,value,w)
        def control(x,bias):
            return pilot(x,bias)[0]
        return trial(lib,n,(w,control),seq)
    return time

def run(test=False):
    torch.set_num_threads(1)
    sim=Fleet()
    seq=collect_input(sim)
    if test:
        spec=Option(room=True,turn=True)
        call=trace(sim.lib,spec,seq)
        a,b=call(1),call(N)
        d=max(float((x[2]-y[2]).abs().max()) for x,y in zip(a,b,strict=True))
        assert np.isfinite(d)
        print(len(seq),'ticks',d,'batch discrepancy, median',np.median([x[1] for x in a]))
        return
    lock=verify('test')
    spec=Option(**lock['plans'][lock['main']]['spec']['pulse'])
    profiles=dict(pulse=spec,unfiltered=Option(),off=Option(forward='off'))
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
