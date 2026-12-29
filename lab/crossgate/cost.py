"""Count instantiated parameters and elapsed worker seconds from actual logs."""
import csv,json,math
import torch
from bounded.decide import selected
from branches.lineage import fetch
from .pilot import readout
from .seal import DIR,verify
from .layouts import SEEDS,DEVELOP

def numbers(m):
    p=list(m.parameters())
    assert all(t.isfinite().all() for t in p)
    return sum(t.numel() for t in p)

def networks():
    totals=[]
    for seed in SEEDS:
        for actor in ('joint','motion','policy'):
            gru,net=fetch(actor,seed,selected('branches/choices.json',actor))
            head=readout('trained','shared',seed)
            assert numbers(head)==numbers(readout('trained','isolated',seed))
            row=dict(observer=numbers(gru),readout=numbers(head),error=numbers(net.uncertainty),
                     student=numbers(net.base),actor=numbers(net.residual))
            total=numbers(net)+numbers(gru)+numbers(head)
            assert total==sum(row.values())
            row.update(full=total,observerWithReadout=row['observer']+row['readout'])
            totals.append(row)
    assert all(r==totals[0] for r in totals)
    return totals[0]

def read(name):
    return json.loads((DIR/name).read_text(encoding='utf8'))

def rows(file):
    with file.open(newline='') as f:return list(csv.DictReader(f))

def report():
    manifest=verify('test')
    scores=read('results.json')
    search=read('choices.json')
    head=read('readout.json')
    fits={key:[] for key in head['modes']}
    prep=[]
    for s in SEEDS:
        folder=DIR/'trained'
        rec,=rows(folder/f'prefix-{s}.csv')
        assert int(rec['seed'])==s and int(rec['train'])==261985 and int(rec['valid'])==29884
        prep.append(float(rec['seconds']))
        for label in fits:
            history=rows(folder/f'{label}-{s}'/'curve.csv')
            assert int(history[-1]['step'])==head['steps']
            choice=min(history,key=lambda row:float(row['validation']))
            fits[label].append(dict(seed=s,selected=int(choice['step']),val=float(choice['validation']),
                                   seconds=float(history[-1]['seconds'])))
    train={k:sum(it['seconds'] for it in values) for k,values in fits.items()}
    training=dict(steps=head['steps'],minibatch=288,train=261985,valid=29884,prepare=sum(prep),
            fit=train,detail=fits,fitAndPrepare=sum(prep)+sum(train.values()))
    test={k:sum(r[k] for r in scores['compute'].values()) for k in ('elapsed','cpuSeconds','decisions','blocks')}
    test['starts']=test['blocks']*128
    assert test['starts']==scores['attempts']==manifest['starts']
    forecast=read('forecasts.json')
    dev=rows(DIR/'development.csv')
    assert len(dev)==3*5*len(DEVELOP)
    dev_blocks=len(dev)+sum(int(r['base'])==DEVELOP[0] for r in dev)
    assert all(math.isfinite(v) and v>0 for v in (*train.values(),*test.values(),*prep))
    return dict(machine='Intel Core i5-12500H, Windows CPU, PyTorch '+manifest['machine']['torch']+
                ', JAX '+read('backend.json')['deps']['jax'],flightRuntime=manifest['machine'],
        counts=networks(),training=training,forecasts=dict(elapsed=sum(forecast['seconds']),queries=forecast['rows']),
        selection=dict(workerSeconds=search['elapsed'],starts=search['n']),
        development=dict(timedStarts=dev_blocks*128,seconds=float(dev[-1]['seconds'])),races=test,
        scope=['Elapsed seconds sum across completed fits or workers, including simultaneous workers.',
               'Training includes prefix creation and optimization through the last validation, including both readouts.',
               'Reuses frozen observers, error models and actors. Their original costs are in the previous archives.',
               'The development time includes parity repeats after the initial controller check. No repeated run enters the scores.',
               'No preflight, earlier pilot, process startup, post-hoc analysis, archive, or video costs.'])
if __name__=='__main__':
    torch.set_num_threads(1)
    out=report()
    (DIR/'compute.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(out['counts'],out['races'],out['training']['fitAndPrepare'])
