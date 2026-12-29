"""Use the same panel, paired intervals and deadlines as the previous trial."""
import math,json,time
from collections import defaultdict
import numpy as np
from bounded.results import totals,flat,panel
from bounded.metrics import R,DRAWS_SEED,Crossed
from bounded.sectors import split
from bounded.deadlines import data as deadlines
from .lock import DIR,verify,h
from .layouts import GRID,SEEDS,PRIMARY
from .logs import allseeds,N,ORDER
from .influence import measure,records
from crossgate.outages import report as outages
from crossgate.results import seeds

def assemble(manifest):
    tables={}
    costs={}
    for role,v in manifest['plans'].items():
        cells=[tuple(z) for z in v['cells']]
        table,recs=allseeds(role,cells,manifest['simulator'])
        tables[role]=table
        costs[role]={k:sum(row[k] for row in recs) for k in ('elapsed','cpuSeconds','decisions','blocks')}
        assert costs[role]['decisions']==sum(r.commands['decisions'] for r in table.values())
        assert all(math.isfinite(z) and z>0 for z in costs[role].values())
    return tables,costs

def identity(table,manifest):
    assert manifest['aliases']['pulse']==manifest['main']
    for name,p in table.items():
        spec=manifest['plans'][name]['spec']
        raw=p.commands
        if 'pulse' in spec:
            cfg=spec['pulse']
            assert 0<=raw['pace_throttle']+raw['pace_slow']<=raw['pace_eligible']<=raw['decisions']
            assert 0<=raw['pace_blocked']<=raw['pace_throttle']
            assert 0<=raw['pace_steered']<=raw['pace_steerCheck']<=raw['decisions']
            assert raw['pace_changed']<=2*(raw['pace_throttle']+raw['pace_slow'])
            if not cfg['room']:assert raw['pace_blocked']==0
            if not cfg['turn']:assert raw['pace_steerCheck']==0
            if cfg['forward']=='off':assert raw['pace_eligible']==raw['pace_changed']==0
            if cfg['forward']!='learned':assert raw['pace_slow']==0
        else:
            assert 'pace_eligible' not in raw
            if spec.get('new',{}).get('lag',-1)<0:assert raw['braked']==0

def compute():
    t=time.perf_counter()
    manifest=verify('test')
    main=manifest['main']
    bench,costs=assemble(manifest)
    primary={k:r[PRIMARY] for k,r in bench.items()}
    identity(primary,manifest)
    boot=Crossed(n=N)
    aggregate=totals(bench)
    pairs=defaultdict(list)
    for a,b in manifest['pairs']:pairs[a].append(b)
    panels=[]
    for k in GRID:
        p=panel(k,bench,boot,pairs)
        # Use the integer tick sum to break ties among equal finish counts.
        def rank(method):
            rec=bench[method][k]
            return (-int(rec.gates.sum()),-int(rec.ok.sum()),
                    int(np.rint(rec.time[rec.ok]*200.).sum()),method)
        p['order']=sorted(p['scores'],key=rank)
        flights={name:records(cells[k]) for name,cells in bench.items() if k in cells}
        p['influence']=measure(flights,SEEDS,ORDER,main,k==PRIMARY)
        if k==PRIMARY:assert p['order'][0] in p['influence']['all']['leaders']
        panels.append(p)
        print(k,len(p['scores']),p['order'][:4],round(time.perf_counter()-t,2),flush=True)
    periods=split(primary,main,boot)
    cut=deadlines(primary,main,boot)
    n=sum(d['n'] for d in aggregate.values())
    assert n==manifest['starts']
    answer=dict(digest=h(DIR/'test.json'),main=main,earlier=manifest['earlier'],aliases=manifest['aliases'],
            primary=[2.,1.6],attempts=n,seeds=SEEDS,layouts=N,draws=R,seed=DRAWS_SEED,
            panels=panels,totals=aggregate,sectors=periods,deadlines=cut,compute=costs,
            outages=outages(bench,main,ORDER,boot))
    verify('test')
    flat([dict(left=main,right=name,n=q['both'],gate=p['through'],seconds=p['seconds'],timeCI=p['ci'])
          for name,q in periods.items() for p in q['parts']],DIR/'sectors.csv')
    flat([dict(speed=p['speed'],gap=p['gap'],method=k,**z) for p in panels for k,z in p['scores'].items()],DIR/'panels.csv')
    flat([dict(speed=p['speed'],gap=p['gap'],left=k,right=l,**z)
          for p in panels for k,cs in p['paired'].items() for l,z in cs.items()],DIR/'pairs.csv')
    flat(list(seeds(bench)),DIR/'by-seed.csv')
    (DIR/'results.json').write_text(json.dumps(answer,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(n,'starts,' ,len(bench),'controllers, seconds',round(time.perf_counter()-t,1))
    return answer
if __name__=='__main__':compute()
