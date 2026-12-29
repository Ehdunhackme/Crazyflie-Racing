"""Regression tests on marked development courses. Never add these to the sample."""
from collections import Counter
from pathlib import Path
from dataclasses import replace
import time,csv,json
import numpy as np
import torch
from bounded.development import score,COLS
from feedback import hits
from fleet import Fleet
from .controller import Option,pilot,PERIOD
from .lock import DIR,verify
from .validation import option,OPTIONS

BASE=Path('tempo/development/62')
OUT=DIR/'checks.json'

def suite():
    torch.set_num_threads(1)
    manifest=verify('training')
    sim=Fleet()
    start=time.perf_counter()
    with (BASE/'screen.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    with (BASE/'flights.csv').open(newline='') as f:trials=list(csv.DictReader(f))
    names={'original':'off','fixed':'fixed','learned':'learned'}
    scores=[]
    sample=[x for x in rows if (float(x['speed']),int(x['gap']))==(2.,16)]
    assert len(sample)==3
    b=int(sample[0]['base'])
    for r in sample:
        identity=r['pilot']
        spec=Option(forward=names[identity])
        ctrl=pilot(spec,62)
        m=ctrl(sim,b,2.,16)
        crossing=hits(sim)
        expected=[float(r[k]) for k in COLS]
        assert np.array_equal(score(m,crossing),expected)
        actual=[row for row in trials if row['pilot']==identity and int(row['base'])==b]
        assert len(actual)==128
        for i,row in enumerate(actual):
            assert int(row['course'])==b+7211*i
            assert tuple(m[i,1:3])==(int(row['reason']),int(row['gates']))
            assert int(row['time_ms'])==5*round(float(m[i,3])*200.)
            assert float(row['min'])==min(d[4] for d in crossing[i] if d[0]>0.)
        for new,old in [('throttle','more'),('slow','less'),('changed','changed'),('eligible','checks')]:
            assert ctrl.pace[new]==int(r[old]),(new,old,ctrl.pace,r)
        scores.append(dict(name=identity,matched=len(actual),elapsed=time.perf_counter()-start))
    # Exercise both signs, one step and the late cancellation of a pulse.
    # Count checks and cancellations. No sweep or nomination uses these rows.
    rules=[]
    for k in ('both','turn','room'):
        buffer=[]
        def trace(t,x,u,raw,tape,live,flags):
            assert torch.isfinite(u).all() and u.abs().max()<=1.00001
            assert torch.all(flags[:,0]==(((x.passed<6)&live) if t%PERIOD==0 else False))
            assert not torch.any(flags[:,1]&flags[:,2])
            assert not torch.any(flags[:,6]&~flags[:,5])
            if t%PERIOD==PERIOD-1:assert not flags[:,3:5].any()
            if t%PERIOD==0:assert not torch.any(flags[:,3]&~flags[:,1])
            if t%PERIOD==1:assert not torch.any(flags[:,3]&(~buffer[-1][:,1]|buffer[-1][:,3]))
            mask=(x.passed>=6)&live
            assert not torch.any(flags[mask,:5])
            buffer.append(flags.clone()&live[:,None])
        ctrl=pilot(option('joint',k),62,trace)
        ctrl(sim,b,2.,16)
        actual=torch.cat(buffer).sum(0)
        assert actual.tolist()==[*ctrl.pace.values(),*ctrl.info]
        guard,turn=OPTIONS[k]
        if guard:assert ctrl.pace['blocked']>0
        else:assert not ctrl.pace['blocked']
        if not turn:assert not ctrl.pace['steered'] and not ctrl.pace['steerCheck']
        assert ctrl.pace['throttle']>0 and ctrl.pace['slow']>0
        rules.append(dict(name=k,counts=ctrl.pace,elapsed=time.perf_counter()-start))
        print(k,ctrl.pace)
    record=dict(training=manifest['utc'],matches=scores,rules=rules,seconds=time.perf_counter()-start)
    print('exact identity',sum(r['matched'] for r in scores),'decisions checked',sum(t['counts']['decisions'] for t in rules))
    if not OUT.exists():
        with OUT.open('x') as f:json.dump(record,f,indent=1,allow_nan=False)
    else:
        old=json.loads(OUT.read_text())
        for r,x in zip(record['rules'],old['rules'],strict=True):assert r['counts']==x['counts']

if __name__=='__main__':suite()
