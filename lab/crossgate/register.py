"""Freeze the head-to-head and the component controls before scoring."""
from dataclasses import asdict,replace
import csv,json
from pathlib import Path
from bounded.configure import imports
from bounded.lock import verify as prior
from .nominees import chosen
from .seal import DIR,verify,commit,h
from .layouts import GRID,PRIMARY,SEEDS,check
from .logs import ORDER,RACES
from .validation import selected
from fleet import Fleet

MAIN='shared'
from .platforms import inputs,reference,ensure_source
def setup(winners,earlier):
    plans={}
    aliases={}
    def register(key,policy,cells=(PRIMARY,)):
        assert key not in aliases
        spec=asdict(policy) if not isinstance(policy,str) else {'earlier':policy}
        name=next((k for k,v in plans.items() if v['spec']==spec),key)
        row=plans.setdefault(name,dict(spec=spec,cells=[]))
        row['cells']=[c for c in GRID if c in row['cells'] or c in cells]
        aliases[key]=name
    main=winners['joint']
    # Head-to-head. The rules apply equally to each validated controller.
    register(MAIN,main,GRID)
    register('motion',winners['motion'],GRID)
    register('policy',winners['policy'],GRID)
    for family,label in zip(('ours','bptt','ppo'),('old','oldmotion','oldpolicy')):
        register(label,earlier[family],GRID)
    for label in ('mpc','reliable','dreamer','ppoactor','bpttactor','jointactor'):
        register(label,label,GRID)
    # Identical previews, changing just the loaded actor.
    for actor in ('warm','clip','path','event','policy','motion'):
        register('swap'+actor,replace(main,actor=actor))
    # Estimation ablations at constant policy.
    register('masked',replace(main,observer='masked'))
    register('isolated',replace(main,observer='isolated'),(PRIMARY,(2.,20)))
    register('original',replace(main,observer='original'),(PRIMARY,(2.,20)))
    # Timing and solver ablations. Also check the two alternatives on the
    # exact same actor regardless of which setting won on validation.
    register('noend',replace(main,weight=0.))
    register('noearly',replace(main,pace='normal'))
    register('neither',replace(main,weight=0.,pace='normal'))
    register('noswitch',replace(main,weight=0.,pace='normal',observer='original'))
    register('reserve',replace(main,pace='reserve'))
    register('fixed',replace(main,pace='fixed'))
    register('residual','joint')
    controls=[('reserve','fixed'),('noend','neither'),('noearly','neither'),
              ('neither','noswitch'),('original','noswitch')]
    pairs=[(MAIN,k) for k in plans if k!=MAIN]
    for a,b in controls:
        pair=(aliases[a],aliases[b])
        if pair[0]!=pair[1] and pair not in pairs and pair[::-1] not in pairs:pairs.append(pair)
    return plans,aliases,pairs

def lock():
    check()
    doc=prior('confirmation')
    old=chosen()
    assert old['ours']==doc['main']
    winners=selected()
    plans,aliases,pairs=setup(winners,old)
    assert not RACES.exists()
    assert not (DIR/'test.json').exists()
    source=verify('search')
    sim=Fleet()
    machine=inputs(sim)
    revision=ensure_source()
    if not (DIR/'origin.json').is_file():assert machine==reference()
    digest=h(sim.lib._name)
    assert source['simulator']==digest and source['machine']==machine
    src=list(imports(['crossgate/register.py','crossgate/start.py','crossgate/results.py',
                      'crossgate/test_results.py','crossgate/test_influence.py','crossgate/audit.py','crossgate/timing.py','crossgate/show.py','crossgate/cost.py']))
    src.extend(['bounded/confirmation.json',*doc['runner'],*doc['dreamer'],DIR/'backend.json',DIR/'engine.py','bounded/nomination.json',
                'branches/nominate.csv','branches/nominated.json','branches/preview.json',
                DIR/'search.json',DIR/'validation.csv',DIR/'choices.json'])
    # Bind the transitive code and the exact checkpoints. The simulator
    # binary itself is machine-specific, so record its SHA separately.
    src.extend(sorted((DIR/'trained').glob('*/weights.pt')))
    runner=sorted({Path(p).as_posix() for p in src})
    assets=[*source['sha256'],*src,*sorted((DIR/'chunks').glob('*.csv'))]
    with (DIR/'layouts.csv').open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow(['course','start'])
        out.writerows(ORDER)
    assets.append(DIR/'layouts.csv')
    total=sum(len(v['cells']) for v in plans.values())*len(ORDER)*len(SEEDS)
    commit('test',assets,earlier=old,main=MAIN,plans=plans,aliases=aliases,pairs=pairs,
           seeds=SEEDS,simulator=digest,machine=machine,revision=revision,starts=total,runner=runner)
    print(len(plans),'policies',total,'paired starts')
if __name__=='__main__':lock()
