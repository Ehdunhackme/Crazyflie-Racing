"""Freeze weighted corrections, competitors and controls before the new race test."""
from dataclasses import asdict,replace
import csv,json
from pathlib import Path
from bounded.configure import imports
from bounded.lock import verify as root
from crossgate.policy import Pilot
from crossgate.platforms import inputs,reference,ensure_source
from crossgate.seal import verify as prior
from .locks import DIR,verify,freeze,h
from .layouts import GRID,PRIMARY,SEEDS,check
from .logs import ORDER,RACES
from .recovery import Variant
from .influence import FIELD
from fleet import Fleet

MAIN='refit'

def setup(winners,previous,older):
    plans={}
    aliases={}
    signatures={}
    def register(key,policy,cells=(PRIMARY,)):
        assert key not in aliases
        if isinstance(policy,Variant):
            if policy.lag<0:policy=replace(policy,scale=1.,lo=.24,high=.44,stale_only=False)
            spec={'new':asdict(policy)}
            if policy.lag<0 and policy.observer in ('shared','original') and policy.factor==1. and not policy.guard:
                # Equivalent to the preceding fixed pace with the brake inactive.
                signature=asdict(Pilot(policy.actor,policy.observer,pace='fixed',weight=policy.weight))
            else:signature=spec
        else:
            spec=asdict(policy) if isinstance(policy,Pilot) else {'earlier':policy}
            signature=spec
        name=next((k for k,v in signatures.items() if v==signature),key)
        signatures[name]=signature
        row=plans.setdefault(name,dict(spec=spec,cells=[]))
        row['cells']=[c for c in GRID if c in row['cells'] or c in cells]
        aliases[key]=name
    main=winners['joint']
    for actor,label in zip(('joint','motion','policy'),(MAIN,'motion','policy')):
        register(label,winners[actor],GRID)
    for actor,label in zip(('joint','motion','policy'),('old','oldmotion','oldpolicy')):
        register(label,previous[actor],GRID)
    for label in ('mpc','reliable','dreamer','ppoactor','bpttactor','jointactor'):
        register(label,label,GRID)
    assert set(plans)==set(FIELD) and all(v['cells']==list(GRID) for v in plans.values())
    for family,key in zip(('ours','bptt','ppo'),('prev','prevmotion','prevpolicy')):
        register(key,older[family])
    for actor in ('motion','policy'):
        register('swap'+actor,replace(main,actor=actor))
    for readout in ('original','shared','history','learned'):
        register(readout,replace(main,observer=readout))
    for key,kw in [('nobrake',dict(lag=-1)),('immediate',dict(lag=0)),('delayed',dict(lag=4)),
                   ('allages',dict(lag=4,stale_only=False)),('stale',dict(lag=4,stale_only=True)),
                   ('nominal',dict(lag=4,scale=0.)),('standard',dict(factor=1.,guard=False)),
                   ('guard',dict(guard=True)),('free',dict(guard=False)),('noend',dict(weight=0.))]:
        register(key,replace(main,**kw))
    # Cross the two terms at the same speed setting to separate their effects.
    register('raw',replace(main,lag=-1,observer='shared'))
    register('refined',replace(main,lag=-1,observer='learned'))
    pairs=[(MAIN,k) for k in plans if k!=MAIN]
    for a,b in [('learned','shared'),('learned','history'),('refined','raw'),('delayed','immediate'),
                ('guard','free'),('allages','stale'),('learned','refined'),('shared','raw'),('delayed','nobrake'),('delayed','nominal'),('motion','oldmotion'),
                ('policy','oldpolicy')]:
        p=aliases[a],aliases[b]
        if p[0]!=p[1] and p not in pairs and p[::-1] not in pairs:pairs.append(p)
    assert len({frozenset(p) for p in pairs})==len(pairs)
    return plans,aliases,pairs

def lock():
    from .validation import selected
    from crossgate.validation import selected as earlier
    check()
    assert not RACES.exists()
    assert not (DIR/'test.json').exists()
    source=verify('search')
    doc=prior('test')
    assert doc['earlier']['ours']==root('confirmation')['main']
    older=doc['earlier']
    last=earlier()
    for label,k in zip(('shared','motion','policy'),('joint','motion','policy')):
        assert asdict(last[k])==doc['plans'][label]['spec']
    winners=selected()
    plans,aliases,pairs=setup(winners,last,older)
    sim=Fleet()
    machine=inputs(sim)
    revision=ensure_source()
    assert doc['revision']==revision
    if not (DIR/'origin.json').is_file():assert machine==reference()
    digest=h(sim.lib._name)
    assert source['simulator']==digest and source['machine']==machine
    if not (DIR/'origin.json').exists():
        assert doc['simulator']==digest and doc['machine']==machine
    else:
        assert json.loads((DIR/'origin.json').read_text())['mode']=='train'
    src=list(imports(['refit/'+p+'.py' for p in ('register','start','results','test_results',
        'test_influence','audit','timing','show','cost','finish_curve')]))
    src.extend(['crossgate/test.json',*doc['runner'],DIR/'__init__.py',DIR/'search.json',
                DIR/'validation.csv',DIR/'choices.json'])
    src.extend(sorted((DIR/'trained').glob('*/model.pt')))
    runner=sorted({Path(p).as_posix() for p in src})
    assets=[*doc['sha256'],*source['sha256'],*src,*sorted((DIR/'chunks').glob('*.csv'))]
    with (DIR/'layouts.csv').open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow(['course','start'])
        out.writerows(ORDER)
    assets.append(DIR/'layouts.csv')
    total=sum(len(v['cells']) for v in plans.values())*len(ORDER)*len(SEEDS)
    freeze('test',assets,earlier=older,main=MAIN,plans=plans,aliases=aliases,pairs=pairs,
           seeds=SEEDS,simulator=digest,machine=machine,revision=revision,starts=total,runner=runner)
    print(len(plans),'policies',total,'paired starts')

if __name__=='__main__':lock()
