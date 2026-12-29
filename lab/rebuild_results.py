"""Rebuild the first study from logs without touching the frozen code.

In verification.summarize the loop receives a dictionary keyed by outage
length. Index it before operating on the array. The original source and
all pre-test hashes stay in place. No other operation on the data changed.
"""
import json,inspect,math,sys
from pathlib import Path
import numpy as np
import verification
from verification import CONTROLLERS,STEPS,N,data
from reproduce import call

def summarize():
    from rare_events import by_course
    by={k:data(k) for k in CONTROLLERS}
    rng=np.random.default_rng(74479)
    sc=rng.multinomial(5,[.2]*5,5000)/5.
    out=[]
    for gap in STEPS:
        a=by['refined'][gap]
        row={}
        for key,values in by.items():
            values=values[gap]
            good=values[:,:,1]>0
            times=np.sort(values[:,:,2][good])
            ix=math.ceil(.9*good.size)-1
            row[key]=dict(n=int(good.size),courses=by_course(good),gates=float(values[:,:,0].mean()),
                          total=int(values[:,:,0].sum()),finished=int(good.sum()),perSeed=good.sum(1).tolist(),
                          mean=float(times.mean()),forward=float((values[:,:,3]/values[:,:,2])[good].mean()),
                          missed=int((values[:,:,4]==3).sum()),bounds=int((values[:,:,4]==2).sum()),
                          timeout=int((values[:,:,4]==4).sum()),t90=float(times[ix]) if len(times)>ix else None)
        draws={k:[] for k in CONTROLLERS[1:]}
        for i in range(0,5000,200):
            wl=rng.multinomial(N,np.full(N,1/N),200)/N
            def avg(x):return np.einsum('rs,ri,si->r',sc[i:i+200],wl,x,optimize=False)
            for k in draws:
                b=by[k][gap]
                ok=(a[:,:,1]*b[:,:,1]).astype(bool)
                t=a[:,:,2]-b[:,:,2]
                draws[k].append(np.stack([avg(a[:,:,0]-b[:,:,0]),100*avg(a[:,:,1]-b[:,:,1]),avg(t*ok)/avg(ok)],axis=1))
        for k,d in draws.items():
            b=by[k][gap]
            ci=np.quantile(np.concatenate(d),[.025,.975],axis=0).T
            ok=(a[:,:,1]*b[:,:,1]).astype(bool)
            row[k].update(gateCI=ci[0].tolist(),finishCI=ci[1].tolist(),timeCI=ci[2].tolist(),
                pairs=int(ok.sum()),dt=float((a[:,:,2]-b[:,:,2])[ok].mean()))
        out.append(dict(gap=gap/10,stats=row))
        for key,x in row.items():
            print(gap,key,x['finished'],x['total'],x['t90'],np.round(x.get('gateCI',[]),5))
    Path('verification.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    return out

def compare():
    original=inspect.getsource(verification.summarize).strip()
    used=inspect.getsource(summarize).strip()
    added='            values=values[gap]\n'
    assert used.count(added)==1 and used.replace(added,'')==original

def rebuild():
    compare()
    call('validate','--logs')
    call('earlier_results')
    call('score_confidence')
    summarize()
    call('arcs')
    call('blackout')
    call('summarize')
    call('validate')

if __name__=='__main__':
    if len(sys.argv)==1:rebuild()
    elif sys.argv==['rebuild_results.py','--verification']:
        compare()
        summarize()
    else:raise SystemExit('Run python rebuild_results.py [--verification]')
