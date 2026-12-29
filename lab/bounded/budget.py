"""Count learned parameters and observed compute from the run records."""
from pathlib import Path
from collections import defaultdict
import csv,math,json
import torch
from branches.manifest import ARMS
from branches.student import Residual
from branches.objective import Slope
from branches.check_fit import trained
from branches.nominate import chosen
from branches.lineage import CONTROL
from .split import SEEDS
from .lock import verify,sha
from .check_fit import report
from .candidates import SCHEME
from .decide import BOUNDED,selected
from count_weights import tensors,total

def read(name):
    return json.loads(Path(name).read_text(encoding='utf8'))
def csv_rows(name):
    with Path(name).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))

def networks(modes):
    config=read('run-record.json')['parameters']
    actor=Residual()
    slope=Slope()
    correction=sum(p.numel() for p in actor.parameters())
    critic=sum(p.numel() for p in slope.parameters())
    assert correction==52035
    counts={k:config[k] for k in ('observer','baseline','actor_residual','confidence_head')}
    counts.update(adaptation=correction,costTrainingOnly=critic,
         ppoTrainingOnly=75*128+129*128+129,full=correction+config['with_error_head'])
    configured={}
    for s in SEEDS:
        gate=total(tensors(f'gate-320-{s+100}.pt'))
        err=total(tensors(f'envelope-{s+100}.pt'))
        for arm,(family,step) in ARMS.items():
            base=total(tensors(f'distilled/{family}-{s}/actor.pt'))
            assert gate+err+base+correction==counts['full']
            actor.load_state_dict(tensors(f'branches/warm/{family}-{s}/residual.pt'))
            d=Path(f'branches/trained/{family}-{step}-{s}')
            for i in (4,8,12,16):actor.load_state_dict(tensors(d/f'policy-{i}.pt'))
            if step!='ppo':slope.load_state_dict(tensors(d/'slope.pt'))
    for m in modes:
        # Count instantiated networks. small includes an initialized zero-output
        # residual to match the pipeline, which has no effect on the output.
        cal=0
        extra=None
        if m in BOUNDED or m=='unbounded':
            prof=selected('bounded/choices.json',BOUNDED.get(m,'refined'))
            val=config['with_error_head' if SCHEME[prof].learned else 'inference_networks']
            cal=16
        elif m in ('mpc','reliable'):val=config['observer']
        elif m=='dreamer':
            val=gate+counts['baseline']+config['dreamer_encoder_dynamics_policy']
            extra='Only the encoder, dynamics and policy are used from the Dreamer checkpoint.'
        elif m.startswith('previous'):
            val=config['inference_networks' if m=='previous' else 'with_error_head']
            cal=16
        elif m.endswith('actor'):val=config['inference_networks']
        else:
            assert m.startswith(('preview','matched')) or m in ARMS or m in CONTROL or m=='uncapped',m
            val=counts['full']
            if m.startswith('small'):extra='The 52,035-parameter residual outputs zero. Its decoder and the error head could be removed.'
        configured[m]=dict(networks=val,coefficients=cal,note=extra)
    return counts,configured

def warm():
    out={}
    for group in ['imitate','imitatemotion','imitateppo']:
        records=[f'branches/warm/{group}-{s}' for s in SEEDS]
        logs=[r for path in records for r in csv_rows(path+'/train.csv')]
        assert len(logs)==10*len(SEEDS)
        def add(name):return sum(int(row[name]) for row in logs)
        out[group]=dict(n=add('n'),decisions=add('decisions'),updates=add('updates'),
            wall=sum(read(p+'/finished.json')['elapsed'] for p in records))
    return out

def scoring():
    spec=verify('confirmation')
    records=read('bounded/results.json')
    assert spec['main']==chosen()['ours']==records['main']
    counts,per_role=networks(spec['policies'])
    new=warm()
    _,updates=trained()
    assert updates==read('branches/updates.json')
    fits,_=report()
    assert fits==read('bounded/updates.json')
    testing=records['compute']
    totalkeys=('elapsed','cpuSeconds','decisions','blocks')
    testing_totals={key:sum(row[key] for row in testing.values()) for key in totalkeys}
    assert testing_totals['blocks']*128==records['attempts']
    combined_testing={}
    for role,v in testing.items():
        for s in SEEDS:
            meta=read(f'bounded/races/{role}-{s}.json')
            assert meta['backend']==('jax-cpu-f32' if role=='dreamer' else 'torch-cpu-f32')
            if 'digest' not in combined_testing:combined_testing['digest']=meta['simulator']
            assert combined_testing['digest']==meta['simulator']
            combined_testing[meta['backend']]=meta['torchVersion']
    selection={}
    for title,path,filename in [('box','bounded/choices','bounded/selection.csv'),
          ('residual','branches/choices','branches/selection.csv'),
          ('preview','branches/preview','branches/preview-selection.csv'),
          ('nominee','branches/nominated','branches/nominate.csv')]:
        r=read(path+'.json')
        logs=csv_rows(filename)
        selection[title]=dict(n=r['n'],elapsed=r['elapsed'],decisions=sum(int(x['decisions']) for x in logs),
            choices={name:row['chosen'] for name,row in r['board'].items()})
        assert r['n']==len(logs)*128
    time=lambda entries:sum(r['wall'] for r in entries.values())
    training_seconds=time(new)+time(updates)+time(fits)
    selection_seconds=sum(m['elapsed'] for m in selection.values())
    diagnostic=read('branches/signals.json')
    return dict(counts=counts,byMethod=per_role,trainingSeconds=training_seconds,selectionSeconds=selection_seconds,
        trainingCPU='Intel Core i5-12500H, PyTorch 2.6, Windows, one CPU thread per fit',
        testingCPU='Linux x86-64 CPU, single CPU per worker, JAX 0.4.33 for DreamerV3',
        testing=combined_testing,initial=new,updates=updates,plan=fits,selection=selection,
        directionalTest=dict(decisions=diagnostic['decisions'],pairs=diagnostic['total']['n'],elapsed=diagnostic['elapsed']),
        races=testing_totals,notes=[
         'Additional recorded worker seconds summed across fits. Includes initialization inside training loops and periodic saves.',
         'No GPU time in this stage. The observer, error model, teachers and first students come from the earlier runs.',
         'Exploration, development diagnostics, program startup, repeated checks, file transfer and rendering are outside these totals.',
         'Training counts include all adaptation arms. The planner fits count antithetic rollouts. Critic labels reuse pairs of continuations.',
         'Primary flights are a subset of the full grid. A decision is a 100 ms simulation command, with early termination allowed.'])
if __name__=='__main__':
    torch.set_num_threads(1)
    obj=scoring()
    Path('bounded/compute.json').write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(obj['counts'],obj['races'],obj['trainingSeconds'],obj['selectionSeconds'])
