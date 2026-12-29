"""Inference weights and incremental compute, without re-counting earlier phases."""
import csv,json
from pathlib import Path
import torch
from crossgate.cost import numbers
from refit.cost import networks as prior
from refit.validation import policy
from .layouts import SEEDS
from .lock import DIR,FAMILIES,verify
from .controller import Option,load

def networks(spec):
    base=prior(policy(spec.actor,spec.source))
    extra=[numbers(load(spec,s)) if spec.forward in ('learned','positive') else 0 for s in SEEDS]
    assert len(set(extra))==1
    n=extra[0]
    return {**base,'pace':n,'full':base['full']+n}

def read(f):
    return json.loads((DIR/f).read_text(encoding='utf8'))

def split_counts(group):
    # A change of the failure indicator inside a 16-tick branch is an event
    # on a decision pair. One training flight can contribute several pairs.
    counts={name:dict(pairs=0,changed=0,flips=0) for name in ('train','stop')}
    for row in group:
        path=DIR/'trained'/(row['actor']+'-'+str(row['seed']))/'collect.csv'
        with path.open(newline='') as f:
            runs=list(csv.DictReader(f))
        assert len(runs)==20
        for part,n in (('train',16),('stop',4)):
            records=[r for r in runs if r['part']==part]
            assert len(records)==n
            assert sum(int(x['pairs']) for x in records)==int(row[part])
            for k in counts[part]:
                counts[part][k]+=sum(int(x[k]) for x in records)
    for k in counts['train']:
        assert sum(p[k] for p in counts.values())==sum(int(r[k]) for r in group)
    return counts

def report():
    manifest=verify('test')
    scores=read('results.json')
    search=read('choices.json')
    with (DIR/'fits.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert [(r['actor'],int(r['seed'])) for r in rows]==[(a,s) for a in FAMILIES for s in SEEDS]
    assert all(int(r['params'])==14114 for r in rows)
    def total(group):
        out={k:sum(int(z[k]) for z in group) for k in
             ('steps','train','stop','original','extra','changed','pairs','forks','flips','greater5','correct','baseline')}
        out.update(seconds=sum(float(z['seconds']) for z in group),cpu=sum(float(z['cpu']) for z in group))
        out['branches']=split_counts(group)
        return out
    data=total(rows)
    data['byActor']={a:total([r for r in rows if r['actor']==a]) for a in FAMILIES}
    params={k:networks(Option(**z)) for k,z in search['active'].items()}
    assert params['joint']['full']==1079324 and params['joint']['pace']==14114
    stats={k:sum(row[k] for row in scores['compute'].values())
           for k in ('elapsed','cpuSeconds','decisions','blocks')}
    stats['starts']=stats['blocks']*128
    assert stats['starts']==scores['attempts']==manifest['starts']
    with Path('tempo/development/62/screen.csv').open(newline='') as f:
        flight=list(csv.DictReader(f))
    launch=read('../tempo/development/62/record.json')
    return dict(machine='Intel Core i5-12500H, Windows, PyTorch '+manifest['machine']['torch']+
                ', JAX '+read('../crossgate/backend.json')['deps']['jax'],flightRuntime=manifest['machine'],
        counts=params,training=data,development=dict(training=launch['seconds'],selection=float(flight[-1]['elapsed']),
             starts=sum(int(x['n']) for x in flight),repeatedTraining='joint-62'),
        selection=dict(workerSeconds=search['elapsed'],starts=search['n']),races=stats,
        scope=['This study reuses the earlier observation and policy networks. Only the pace head is trained here.',
               'Elapsed seconds are summed across workers. They are distinct from process CPU seconds.',
               'The prior development pilot is counted separately. The first joint fit repeats it and is still one fit.',
               'Measure only collection, training, candidate evaluation and scoring. No graphics, integrity checks or archive builds.',
               'A repeated course with a new method is a new start. The total number of test layouts is unchanged.'])

if __name__=='__main__':
    torch.set_num_threads(1)
    out=report()
    (DIR/'compute.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(out['counts']['joint'],out['races'],out['training']['seconds'])
