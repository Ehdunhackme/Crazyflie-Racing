"""Count only modules used at inference and sum actual worker time by phase."""
import csv,json,math
import torch
from .locks import DIR,verify
from .layouts import SEEDS,DEVELOP
from .recovery import estimator,Variant
from .predictions import scores as prediction
from .report_recovery import alarms,braking,compare,read as rows
from crossgate.cost import numbers

def networks(spec):
    values=[]
    for seed in SEEDS:
        begin,net=estimator(spec,seed)
        world=begin()
        gain=0
        if spec.observer in ('learned','history'):
            gain=numbers(world.head) if world.head is not None else 0
            world=world.filter
        if spec.observer!='original':
            extra=numbers(world.model)
            world=world.gru
        else:extra=0
        r=dict(observer=numbers(world),readout=extra,gain=gain,error=numbers(net.uncertainty),
               student=numbers(net.base),actor=numbers(net.residual))
        n=numbers(world)+extra+gain+numbers(net)
        assert n==sum(r.values())
        values.append(dict(**r,full=n,observerWithReadout=numbers(world)+extra+gain))
    assert all(r==values[0] for r in values)
    return values[0]

def read(name):
    return json.loads((DIR/name).read_text(encoding='utf8'))

def report():
    manifest=verify('test')
    scores=read('results.json')
    search=read('choices.json')
    train=read('training.json')
    controls={n:Variant(**ep) for n,ep in search['active'].items()}
    params={k:networks(s) for k,s in controls.items()}
    pred=prediction()
    assert networks(Variant())['gain']==pred['parameters']
    training=dict(updates=train['steps'],minibatch=train['batch'],train=261985,valid=29884,
                  selected=pred['iteration'],seconds=pred['training'])
    test={k:sum(r[k] for r in scores['compute'].values()) for k in ('elapsed','cpuSeconds','decisions','blocks')}
    test['starts']=test['blocks']*128
    assert test['starts']==scores['attempts']==manifest['starts']
    assert all(math.isfinite(x) and x>0 for x in [pred['training'],pred['forecast'],*test.values()])
    observations=alarms()
    dev=compare()
    pilot={}
    for name in ('braking','extra','optional','uniform'):
        path=DIR/name
        if path.is_dir():
            pilots=braking(path)
            pilot[name]=dict(n=sum(z['n'] for z in pilots.values()),seconds=sum(z['elapsed'] for z in pilots.values()))
    return dict(machine='Intel Core i5-12500H, Windows CPU, PyTorch '+manifest['machine']['torch']+
                ', JAX '+read('../crossgate/backend.json')['deps']['jax'],flightRuntime=manifest['machine'],
        counts=params,training=training,forecasts=dict(elapsed=pred['forecast'],queries=read('forecasts.json')['rows']),
        selection=dict(workerSeconds=search['elapsed'],starts=search['n']),
        development=dict(starts=sum(z['n'] for z in dev.values()),repeated=len(dev)*128,
                seconds=sum(z['elapsed'] for z in dev.values()),alarmsSeconds=observations['elapsed'],
                passive=observations['batches']*128,**pilot),races=test,
        scope=['Wall seconds summed over workers. Two simultaneous workers count twice.',
               'Only the gain is fit here. Training includes prefix preparation and the final validation pass.',
               'All other modules reuse weights counted in the preceding studies. Numerical solves have no weights.',
               'Warmup pilot, debugging, passive near misses replay, score audits and rendering are excluded.',
               'Clocked development repeats and passive replays are outside the final sample.'])

if __name__=='__main__':
    torch.set_num_threads(1)
    out=report()
    (DIR/'compute.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(out['counts']['joint'],out['races'],out['training']['seconds'])
