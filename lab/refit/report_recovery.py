"""Descriptive, reused validation and development rows only. Excludes race tests."""
from collections import defaultdict
import csv,math,json
from .summarize_near import missed,describe
from .locks import DIR
from .layouts import SEEDS

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def total(r,k):
    return int(sum(int(float(t[k])) for t in r))
def add(r,k):
    return math.fsum(float(t[k]) for t in r)

def alarms(partial=False):
    folder=DIR/'alarms'
    decisions=[]
    data=[]
    for seed in SEEDS:
        if partial and not (folder/f'decisions-{seed}.csv').exists():continue
        records=read(folder/f'{seed}.csv')
        ticks=read(folder/f'decisions-{seed}.csv')
        assert len(ticks)==8 and all(int(z['seed'])==seed for z in ticks+records)
        assert len(records)==len({(r['base'],r['lane'],r['gate']) for r in records})
        data.extend(records)
        decisions.extend(ticks)
    if not data:return {}
    danger=[r for r in data if float(r['clearance'])<0.]
    close=[r for r in data if 0.<=float(r['clearance'])<.1]
    safe=[r for r in data if float(r['clearance'])>=0.]
    result={}
    for j in ('0','4','6'):
        def count(rows):return sum(float(z['r'+j])>.30 for z in rows)
        result[j]=dict(fail=count(danger),ok=count(safe),tight=count(close),
                       modified=total(decisions,'b'+j),magnitude=add(decisions,'cost'+j))
    return dict(batches=len(decisions),attempts=len(data),decisions=total(decisions,'decisions'),
        misses=len(danger),cleared=len(safe),tight=len(close),flags=result,
        elapsed=max(float(q['elapsed']) for q in decisions))

def summary(group):
    n=total(group,'n')
    finished=total(group,'finish')
    passed=total(group,'gates')
    return dict(n=n,gates=passed,finished=finished,seconds=add(group,'time')/finished,
        miss=total(group,'miss'),bounds=total(group,'bounds'),
        within10=total(group,'lt10'),within5=total(group,'lt05'),
        decisions=total(group,'decisions'),rms=add(group,'rms')/len(group),
        worst=min(float(r['min']) for r in group))

def braking(folder=DIR/'braking',partial=False):
    if not folder.exists() and partial:return {}
    plan=json.loads((folder/'plan.json').read_text())
    out={}
    for key in plan['pilots']:
        target=folder/f'{key}.csv'
        if partial and not target.exists():continue
        group=read(target)
        assert [[int(r['seed']),int(r['base']),float(r['speed']),int(r['gap'])] for r in group]==plan['cases']
        assert all(r['name']==key for r in group)
        out[key]=dict(**summary(group),braked=total(group,'braked'),elapsed=float(group[-1]['elapsed']))
    return out

def compare():
    groups=defaultdict(list)
    inputs=read(DIR/'development.csv')
    for row in inputs:
        groups['-'.join([row['actor'],row['observer']])].append(row)
    assert len(groups)==9 and all(len(z)==6 for z in groups.values())
    return {k:dict(**summary(rows),elapsed=add(rows,'seconds')) for k,rows in groups.items()}

if __name__=='__main__':
    z=missed()
    data=dict(replays=dict(all=describe(z),early=describe([r for r in z if r['gap']<.5]),
        late=describe([r for r in z if r['gap']>=.5])),feedback=compare(),passive=alarms(),recovery=braking())
    print(json.dumps(data,indent=2,allow_nan=False))
