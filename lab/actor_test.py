"""On the same starts, how does changing only the actor affect the race?

The primary condition is fixed. The raw comparison uses the same observer
and no planning. The controlled swap holds even the 16 learned gains fixed at
the joint actor's settings. These are interventions, not optimized opponents.
"""
from report import Paired,SEEDS,L
import numpy as np

SWAP={'motion':'planmotion','critic':'plancritic','ppo':'planppo'}
OTHER=('dreamer','mpc','reliable')
CONDITION=(2.,16)

def paired_change(x,boot):
    assert x.shape==(len(SEEDS),L)
    by=x.mean(1)
    leave=[float(np.delete(by,i).mean()) for i in range(len(by))]
    return dict(mean=float(x.mean()),ci=np.percentile(boot.dist(x),[2.5,97.5]).tolist(),
                bySeed=by.tolist(),withoutSeed=leave)

def change(a,b,boot):
    return dict(gates=paired_change(a.gates-b.gates,boot),
                percentagePoints=paired_change(100.*(a.ok.astype(float)-b.ok),boot),
                more=int((a.gates>b.gates).sum()),less=int((a.gates<b.gates).sum()),
                same=int((a.gates==b.gates).sum()))

def measure(bench,boot):
    def get(k):return bench[k][CONDITION]
    def interval(x,mask):
        if not mask.any():return None
        # One shared eligibility set for all four times. Do not subtract
        # two deltas measured on different sets of successful layouts.
        num=boot.dist(np.where(mask,x,0.))
        den=boot.dist(mask)
        val=num[den>0]/den[den>0]
        return dict(seconds=float(x[mask].mean()),interval=np.percentile(val,[2.5,97.5]).tolist(),
                    valid=int(len(val)))
    original,full=get('flight'),get('refined')
    raw={k:change(original,get(k),boot) for k in (*SWAP,*OTHER)}
    swaps={}
    for name,code in SWAP.items():
        other,planned=get(name),get(code)
        common=original.ok & full.ok & other.ok & planned.ok
        dt0=original.time-other.time
        dt1=full.time-planned.time
        diff=(full.gates-planned.gates)-(original.gates-other.gates)
        fail=(full.ok.astype(int)-planned.ok)-(original.ok.astype(int)-other.ok)
        swaps[name]=dict(method=code,paired=change(full,planned,boot),
                         gateInteraction=paired_change(diff,boot),
                         ppInteraction=paired_change(100.*fail,boot),
                         nFinishAll=int(common.sum()),rawTime=interval(dt0,common),
                         swapTime=interval(dt1,common),timeInteraction=interval(dt1-dt0,common))
    return dict(n=int(original.gates.size),raw=raw,swaps=swaps)

def verify(record,scores):
    # Rebuild the paired means from marginal gate counts and differences.
    def verify_change(vals,expected):
        assert abs(vals['mean']-expected)<1e-10
        assert abs(np.mean(vals['withoutSeed'])-expected)<1e-10
        assert abs(np.mean(vals['bySeed'])-expected)<1e-10
        for j,m in enumerate(vals['withoutSeed']):
            assert abs(m*4+vals['bySeed'][j]-5*expected)<1e-9
        assert np.isfinite(vals['ci']).all() and vals['ci'][0]<=vals['ci'][1]
    def check(row,a,b):
        assert row['more']+row['less']+row['same']==record['n']==5*512
        verify_change(row['gates'],scores[a]['gates']-scores[b]['gates'])
        verify_change(row['percentagePoints'],scores[a]['pct']-scores[b]['pct'])
    for name,raw in record['raw'].items():
        check(raw,'flight',name)
        if name in SWAP:
            x=record['swaps'][name]
            assert x['method']==SWAP[name]
            check(x['paired'],'refined',SWAP[name])
            verify_change(x['gateInteraction'],x['paired']['gates']['mean']-raw['gates']['mean'])
            verify_change(x['ppInteraction'],x['paired']['percentagePoints']['mean']-raw['percentagePoints']['mean'])
            if x['nFinishAll']:
                assert abs(x['swapTime']['seconds']-x['rawTime']['seconds']-x['timeInteraction']['seconds'])<1e-9

if __name__=='__main__':
    from report import load
    keys=('refined','flight',*SWAP,*SWAP.values(),*OTHER)
    tests={k:load(k) for k in keys}
    record=measure(tests,Paired())
    verify(record,{k:tests[k][CONDITION].stats() for k in keys})
    for k,val in record['swaps'].items():
        print('Joint minus',k,'raw gates %.6f, swap %.6f, delta %.6f'%(
              record['raw'][k]['gates']['mean'],val['paired']['gates']['mean'],val['gateInteraction']['mean']),
              val['gateInteraction']['ci'],'all four finished',val['nFinishAll'])
