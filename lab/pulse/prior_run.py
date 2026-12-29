"""Check the shape of paired time differences against all three incumbents."""
import csv,statistics
from .layouts import PRIMARY,SEEDS
from .logs import ORDER,RACES
from .lock import h
import json

def successes(key,seed):
    base=RACES/f'{key}-{seed}'
    path=base.with_suffix('.csv')
    assert h(path)==json.loads(base.with_suffix('.json').read_text())['digest']
    with path.open(newline='') as f:
        rows=[x for x in csv.DictReader(f) if (float(x['speed']),int(x['gap']))==PRIMARY]
    assert [(int(x['course']),int(x['start'])) for x in rows]==list(ORDER)
    assert all((x['mode'],int(x['seed']))==(key,seed) for x in rows)
    return [round(float(x['time'])*200.)*5 if x['result']=='1' else None for x in rows]

def transitions(data,manifest):
    table={}
    for a,b in [(manifest['main'],'old'),('motion','oldmotion'),('policy','oldpolicy')]:
        d=data['panels'][0]['paired'][a][b]
        results=[]
        won=lost=0
        for s in SEEDS:
            left=successes(a,s)
            right=successes(b,s)
            delta=[t-u for t,u in zip(left,right,strict=True) if t is not None and u is not None]
            won+=sum(t is not None and u is None for t,u in zip(left,right,strict=True))
            lost+=sum(t is None and u is not None for t,u in zip(left,right,strict=True))
            results.append(delta)
        diff=[x for sample in results for x in sample]
        assert (len(diff),won,lost)==(d['both'],d['won'],d['lost'])
        assert abs(statistics.mean(diff)*.001-d['delta'])<1.e-10
        table[a]=dict(earlier=b,won=won,lost=lost,both=len(diff),
             quicker=sum(x<0 for x in diff),equal=diff.count(0),slower=sum(x>0 for x in diff),
             mean=statistics.mean(diff),median=statistics.median(diff),ci=[z*1000. for z in d['timeCI']],
             means=[statistics.mean(t) for t in results],t90=d['delta90'],t90CI=d['paired90CI'])
    return table
