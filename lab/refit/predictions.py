"""Small numerical extract for the article. Distances in metres until display."""
import csv,json
from .locks import DIR,verify
from .layouts import SEEDS

def select(d,speed,slot,group):
    found=[p for p in d['panels'] if (p['speed'],p['slot'],p['byCount'])==(speed,slot,group)]
    assert len(found)==1
    return found[0]

def compact(records):
    arr=[]
    for c in records['cells']:
        if c['measure']=='xyz' or c['seconds']==2.:
            a=c['values']
            diff=c['contrasts']['shared']
            arr.append(dict(t=c['seconds'],arrival=c['measure']=='arrival',
                       methods={k:m['mean'] for k,m in a.items()},
                       delta=diff['mean'],ci=diff['ci'],above={k:m['above'] for k,m in a.items()},
                       riskCI=diff['aboveCI'],seeds=[x-y if x is not None and y is not None else None
                         for x,y in zip(a['learned']['seed'],a['shared']['seed'],strict=True)]))
    return dict(n=records['n'],courses=records['courses'],horizons=arr[:5],last=arr[4],arrival=arr[-1])

def scores():
    doc=verify('diagnostic')
    forecast=json.loads((DIR/'forecasts.json').read_text())
    a,b=(compact(select(forecast,2.,i,'all')) for i in (1,2))
    assert a['n']==b['n']==5120 and a['courses']==b['courses']==1024
    assert b['last']['delta']==forecast['primary']['contrasts']['shared']['mean']
    allslots=[a,b,compact(select(forecast,0.,2,'all'))]
    assert all([r['t'] for r in p['horizons']]==[0.,.5,1.,1.6,2.] and not p['last']['arrival']
               and p['arrival']['arrival'] for p in allslots)
    strata=[]
    for label in ('few','middle','many'):
        s=compact(select(forecast,2.,2,label))
        strata.append(dict(quality=label,n=s['n'],courses=s['courses'],xy=s['last']))
    assert sum(s['n'] for s in strata)==b['n']
    total=0.
    steps=[]
    count=[]
    from .stream import load_gain
    for seed in SEEDS:
        base=DIR/'trained'/str(seed)
        model=load_gain('trained',seed)
        count.append(sum(p.numel() for p in model.parameters()))
        with (base/'validation.csv').open(newline='') as f:
            total+=float(list(csv.DictReader(f))[-1]['seconds'])
        with (base/'curve.csv').open(newline='') as f:
            best=min(csv.DictReader(f),key=lambda r:float(r['validation']))
            steps.append(int(best['step']))
    assert count==[3797]*len(SEEDS),count
    return dict(next=a,second=b,other=allslots[2],parts=strata,parameters=count[0],
        training=total,iteration=steps,forecast=sum(forecast['seconds']),frozen=doc['utc'])

if __name__=='__main__':
    data=scores()
    print(data['parameters'],data['iteration'],data['training'],data['forecast'])
    print(data['second']['last'])
