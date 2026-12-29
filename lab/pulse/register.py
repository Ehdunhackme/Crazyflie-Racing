"""Record the final paired course settings, control list, and exact dependencies."""
from dataclasses import asdict,replace
import csv,json
from pathlib import Path
from bounded.configure import imports
from crossgate.platforms import inputs,ensure_source
from refit.locks import verify as preceding
from refit.validation import policy as base
from .layouts import GRID,PRIMARY,SEEDS,check
from .logs import ORDER,RACES
from .lock import DIR,h,verify,freeze
from .influence import FIELD
from .validation import OPTIONS,option,selected
from fleet import Fleet

MAIN='pulse'

def setup(winners,refit):
    plans={}
    aliases={}
    def add(key,spec,cells=(PRIMARY,)):
        assert key not in aliases
        if not isinstance(spec,dict):
            # A reserve with the throttle disabled can never veto a request.
            if spec.forward=='off':spec=replace(spec,room=False)
            if spec.forward=='off' and not spec.turn:
                spec={'new':asdict(base(spec.actor,spec.source))}
            else:spec={'pulse':asdict(spec)}
        name=next((k for k,v in plans.items() if v['spec']==spec),key)
        aliases[key]=name
        r=plans.setdefault(name,dict(spec=spec,cells=[]))
        r['cells']=[c for c in GRID if c in cells or c in r['cells']]
    def copy(a,b,cells=(PRIMARY,)):
        add(a,refit['plans'][b]['spec'],cells)
    actors=('joint','motion','policy')
    for a,b in zip(actors,(MAIN,'motion','policy'),strict=True):
        add(b,winners[a],GRID)
    for a,b in zip(('old','oldmotion','oldpolicy'),('refit','motion','policy'),strict=True):
        copy(a,b,GRID)
    for key in ('dreamer','mpc','reliable','jointactor','ppoactor','bpttactor'):
        copy(key,key,GRID)
    assert set(plans)==set(FIELD) and all(r['cells']==list(GRID) for r in plans.values())
    for suffix in ('','motion','policy'):
        copy('shared'+suffix,'old'+suffix)
        copy('prev'+suffix,'prev'+suffix)
    primary=winners['joint']
    for label in OPTIONS:add(label,option('joint',label))
    for name,mode in [('nopulse','off'),('fixed','fixed'),('positive','positive')]:
        add(name,replace(primary,forward=mode))
    add('guarded',replace(primary,forward='off',room=False,turn=False))
    add('always',replace(primary,forward='fixed',room=False,turn=False))
    for actor in ('motion','policy'):add('swap'+actor,replace(primary,actor=actor))
    pairs=[(MAIN,k) for k in plans if k!=MAIN]
    for a,b in [('motion','oldmotion'),('policy','oldpolicy'),('pace','guarded'),('pace','always'),
                ('both','room'),('both','turn'),('room','pace'),('turn','pace'),
                ('fixed','nopulse'),('positive','nopulse')]:
        x=aliases[a],aliases[b]
        if x[0]!=x[1] and x not in pairs and x[::-1] not in pairs:pairs.append(x)
    return plans,aliases,pairs

def lock():
    check()
    assert not RACES.exists() and not (DIR/'test.json').exists()
    source=verify('search')
    prior=preceding('test')
    winners=selected()
    plans,aliases,pairs=setup(winners,prior)
    sim=Fleet()
    revision=ensure_source()
    assert revision==prior['revision']
    machine=inputs(sim)
    assert machine==prior['machine']==source['machine']
    digest=h(sim.lib._name)
    assert digest==prior['simulator']==source['simulator']
    code=['register','start','results','audit','test_results','test_influence',
          'timing','show','cost','finish_curve']
    src=list(imports(['pulse/'+p+'.py' for p in code]))
    src.extend(['refit/test.json',*prior['runner'],DIR/'__init__.py',DIR/'search.json',
                DIR/'validation.csv',DIR/'choices.json'])
    src.extend(sorted((DIR/'trained').glob('*/selected.pt')))
    runner=sorted({Path(p).as_posix() for p in src})
    assets=[*prior['sha256'],*source['sha256'],*src,*sorted((DIR/'chunks').glob('*.csv'))]
    with (DIR/'layouts.csv').open('x',newline='') as f:
        fcsv=csv.writer(f)
        fcsv.writerow(['course','start'])
        fcsv.writerows(ORDER)
    assets.append(DIR/'layouts.csv')
    total=sum(len(v['cells']) for v in plans.values())*len(ORDER)*len(SEEDS)
    freeze('test',assets,earlier=prior['earlier'],main=MAIN,plans=plans,aliases=aliases,pairs=pairs,
           seeds=SEEDS,simulator=digest,machine=machine,revision=revision,starts=total,runner=runner)
    print(len(plans),'programs',total,'paired starts')

if __name__=='__main__':lock()
