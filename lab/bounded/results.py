"""Score the locked confirmation run with a crossed, paired bootstrap."""
from pathlib import Path
import csv,json,time,math
from collections import Counter
import numpy as np
from .split import GRID,SEEDS,FINAL,PRIMARY
from .metrics import R,N,DRAWS_SEED,Crossed,interval,time_ci,DIR,RACES,load
from .lock import verify,sha
from .deadlines import data as deadlines
from .telemetry import aggregate as usage
from .sectors import ticks,split

RESULTS=DIR/'results.json'
FLAT=DIR/'panels.csv'
SEED_TABLE=DIR/'by-seed.csv'
PAIRS=DIR/'pairs.csv'

def tables(manifest):
    bench={}
    costs={}
    engines=set()
    for mode,settings in manifest['policies'].items():
        grid=[tuple(k) for k in settings]
        assert len(set(grid))==len(grid) and set(grid)<=set(GRID) and PRIMARY in grid
        timing=[]
        for s in SEEDS:
            stem=RACES/f'{mode}-{s}'
            info=json.loads(stem.with_suffix('.json').read_text())
            assert info['mode']==mode and info['seed']==s and len(info['cumulative'])==len(grid)
            assert info['digest']==sha(stem.with_suffix('.csv'))
            assert info['blocks']==len(grid)*len(FINAL)
            assert all(math.isfinite(info[k]) and info[k]>0 for k in ('elapsed','cpuSeconds','decisions'))
            engines.add(info['simulator'])
            timing.append(info)
        costs[mode]={k:sum(r[k] for r in timing) for k in ('elapsed','cpuSeconds','decisions','blocks')}
        by=load(mode,grid)
        for meta in timing:
            assert [(k['base'],k['speed'],k['gap']) for k in meta['control']]==[(b,v,q) for v,q in grid for b in FINAL]
        for key,q in by.items():
            blocks=[r for meta in timing for r in meta['control'] if (r['speed'],r['gap'])==key]
            q.commands=usage(blocks,q)
            if key==PRIMARY:q.clock=ticks(blocks,q)
            else:assert all('passTicks' not in r for r in blocks)
        decisions=sum(int(np.ceil(q.time*10.-1.e-4).sum()) for q in by.values())
        assert decisions==costs[mode]['decisions'],(mode,decisions,costs[mode])
        bench[mode]=by
    assert len(engines)==1,'All confirmation runs must use the same simulator binary'
    return bench,costs

def comparison(boot,a,b,ta,tb):
    paired=boot.comparison(a,b)
    paired.update(boot.reliability(ta,tb))
    u,v=a.summary(),b.summary()
    paired.update(delta90=u['t90']-v['t90'] if u['t90'] and v['t90'] else None,
        gateBySeed=(a.gates-b.gates).mean(1).tolist(),
        finishBySeed=(a.ok.astype(int)-b.ok.astype(int)).sum(1).tolist(),
        secondsA=u['seconds'],secondsB=v['seconds'])
    return paired

def panel(key,bench,boot,pairs):
    table={method:allsets[key] for method,allsets in bench.items() if key in allsets}
    ci={}
    times={}
    for name,q in table.items():
        z=q.summary()
        z['gatesCI']=interval(boot.mean(q.gates))
        z['finishCI']=interval(100.*boot.mean(q.ok))
        times[name]=boot.times(q)
        z['t90CI']=time_ci(times[name])
        z['t90Finite']=int(np.isfinite(times[name]).sum())
        z['commands']=q.commands
        ci[name]=z
    comparisons={}
    for mode,vs in pairs.items():
        if mode not in table:continue
        comparisons[mode]={}
        for rival in vs:
            if rival in table:
                assert rival!=mode
                comparisons[mode][rival]=comparison(boot,table[mode],table[rival],times[mode],times[rival])
    order=sorted(ci,key=lambda x:(-ci[x]['total'],-ci[x]['finished'],ci[x]['seconds'] or 1.e6,x))
    return dict(speed=key[0],gap=key[1]/10,scores=ci,paired=comparisons,order=order)

def totals(bench):
    # These are repeated flights, not extra independent layout draws.
    data={}
    for name,test in bench.items():
        flights=sum(q.ok.size for q in test.values())
        done=sum(int(q.ok.sum()) for q in test.values())
        hits=sum(int(q.gates.sum()) for q in test.values())
        failures=sum((~q.ok).astype(int) for q in test.values())
        data[name]=dict(n=flights,finish=done,gates=hits,missing=8*flights-hits,conditions=len(test),
                        layoutsWithFailure=int((failures.sum(0)>0).sum()),missesBySeed=failures.sum(1).tolist())
    return data

def flat(rows,out,extra=()):
    records=[]
    keys=[]
    for r in rows:
        row={}
        for key,val in r.items():
            if type(val) in (str,int,float,bool) or val is None:
                row[key]=val
            elif type(val)==list and key.endswith('CI'):
                row[key+'_low'],row[key+'_high']=val
        records.append(row)
        for k in row:
            if k not in keys:keys.append(k)
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(records)

def compute():
    t=time.monotonic()
    manifest=verify('confirmation')
    modes=manifest['policies']
    bench,costs=tables(manifest)
    boot=Crossed()
    panels=[]
    for key in GRID:
        row=panel(key,bench,boot,manifest['pairs'])
        panels.append(row)
        print(key,len(row['scores']),row['order'][:6],round(time.monotonic()-t,2),flush=True)
    aggregate=totals(bench)
    fixed=deadlines({name:allsets[PRIMARY] for name,allsets in bench.items()},manifest["main"],boot)
    periods=split({name:a[PRIMARY] for name,a in bench.items()},manifest['main'],boot)
    flat([dict(left=manifest['main'],right=name,n=q['both'],gate=p['through'],seconds=p['seconds'],timeCI=p['ci'])
          for name,q in periods.items() for p in q['parts']],DIR/'sectors.csv')
    info=dict(sectors=periods,deadlines=fixed,digest=sha(DIR/'confirmation.json'),draws=R,seed=DRAWS_SEED,primary=[2.,1.6],seeds=list(SEEDS),
              layouts=N,main=manifest['main'],panels=panels,totals=aggregate,compute=costs,
              attempts=sum(k['n'] for k in aggregate.values()))
    flat([dict(speed=p['speed'],gap=p['gap'],method=k,**z) for p in panels for k,z in p['scores'].items()],FLAT)
    flat([dict(speed=p['speed'],gap=p['gap'],left=k,right=l,**z)
          for p in panels for k,cs in p['paired'].items() for l,z in cs.items()],PAIRS)
    raw=[]
    for name,items in bench.items():
        for (v,ticks),q in items.items():
            for i,s in enumerate(SEEDS):
                ok=q.ok[i]
                ts=np.sort(q.time[i,ok])
                j=math.ceil(.9*len(ok))
                raw.append(dict(speed=v,gap=ticks/10,method=name,seed=s,n=len(ok),gates=int(q.gates[i].sum()),
                    finish=int(ok.sum()),mean=float(np.mean(ts)) if len(ts) else None,
                    t90=float(ts[j-1]) if j<=len(ts) else None))
    flat(raw,SEED_TABLE)
    RESULTS.write_text(json.dumps(info,allow_nan=False,indent=1)+'\n',encoding='utf8')
    print('Races',info['attempts'],'wall',round(time.monotonic()-t,1))
    verify('confirmation')
    return info

if __name__=='__main__':compute()
