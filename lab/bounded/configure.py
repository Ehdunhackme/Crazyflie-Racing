"""Dependency lists and launch checks shared by single-pass and planning tests."""
from pathlib import Path
import csv,ast,json
from .lock import sha,verify
from .metrics import DIR,ORDER,RACES
from .split import SEEDS,GRID,PRIMARY
from .ranking import choose

def imports(roots):
    # Include dependencies imported only inside a baseline factory.
    stack=[Path(f) for f in roots]
    seen=set()
    while stack:
        f=stack.pop()
        if f in seen:continue
        seen.add(f)
        tree=ast.parse(f.read_text(encoding='utf8'),filename=f.as_posix())
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import):
                names.extend((a.name,0) for a in node.names)
            if isinstance(node,ast.ImportFrom) and node.module:names.append((node.module,node.level))
            for name,local in names:
                p=(f.parent if local else Path('.'))/Path(*name.split('.')).with_suffix('.py')
                if p.is_file():stack.append(p)
    return {f.as_posix() for f in seen}

def files(roles):
    src=imports(['bounded/race.py','bounded/probe.py','bounded/capture.py'])|{'bounded/__init__.py','branches/__init__.py'}
    src.update(('camera-best.pt','quad.xml','race.cpp','camera.h','rigid.cpp','mpc-validation.csv',
        'chosen.json','confidence.csv','candidates.json','bounded/choices.json','branches/choices.json'))
    if any(n.startswith('preview') for n in roles):
        src.add('branches/preview.json')
    for seed in SEEDS:
        src.add(f'gate-320-{seed+100}.pt')
        src.add(f'envelope-{seed+100}.pt')
        for key in ['flight','ppo','motion']:
            for f in ['actor.pt','selected.npy','validation.csv']:src.add(f'{key}-{seed}/{f}')
        for role in ('refined','awaremotion','awareppo'):src.add(f'bounded/training/{role}-{seed}.csv')
        for actor in ['imitate','imitatemotion','imitateppo']:
            src.add(f'distilled/{actor}-{seed}/actor.pt')
            src.add(f'branches/warm/{actor}-{seed}/residual.pt')
    from branches.manifest import ARMS
    record=json.loads(Path('branches/choices.json').read_text())['board']
    for key,(actor,mode) in ARMS.items():
        step=int(record[key]['chosen'].split('x')[0])
        for seed in SEEDS:src.add(f'branches/trained/{actor}-{mode}-{seed}/policy-{step}.pt')
    dream={f for f in src if f.endswith('.py') and not f.startswith('branches/')}
    dream.update(('camera-best.pt','quad.xml','race.cpp','camera.h','rigid.cpp','chosen.json'))
    for seed in SEEDS:
        dream.add(f'gate-320-{seed+100}.pt')
        dream.add(f'dreamer-{seed}/policy.npz')
    return sorted(src),sorted(dream)

def check_selection():
    from .select import TRIALS,OPTIONS
    from branches.select import TRIALS as TRIALS_M,OPTIONS as OPTIONS_M
    for folder,scheme,order in ((DIR,OPTIONS,TRIALS),(Path('branches'),OPTIONS_M,TRIALS_M)):
        assert choose(folder/'selection.csv',scheme,order)==json.loads((folder/'choices.json').read_text())

def commit(plan,pairs,main,film,additions=()):
    from datetime import datetime,timezone
    from .split import check
    from branches.courses import check as check_actor
    check()
    check_actor()
    assert not any(RACES.glob('*.csv')) and not any(RACES.glob('*.tmp'))
    assert main in plan and set(plan[main])==set(GRID)
    for key,settings in plan.items():
        assert PRIMARY in settings and set(settings)<=set(GRID) and len(set(settings))==len(settings)
    for key,vs in pairs.items():
        assert key in plan and key not in vs and len(set(vs))==len(vs) and set(vs)<=set(plan)
    from .capture import LABELS
    assert film[0]==main and len(set(film))==len(film) and set(film)<=set(plan) and set(film)<=set(LABELS)
    check_selection()
    runner,dreamer=files(plan)
    allfiles=set(runner+dreamer)|set(additions)
    previous=json.loads(Path('frozen.json').read_text())['sha256']
    for name in allfiles:
        if name in previous:assert sha(name)==previous[name]
    for doc in ('l_select','m_select'):
        allfiles.add('bounded/'+doc+'.json')
        allfiles.update(verify(doc)['sha256'])
    for base in ('branches','bounded'):
        allfiles.add(base+'/selection.csv')
        allfiles.add(base+'/choices.json')
    allfiles.update(('bounded/results.py','bounded/audit.py','bounded/test_metrics.py','bounded/configure.py',
                     'bounded/confirm.py','bounded/CONFIRMATION.md','bounded/deadlines.py','bounded/failures.py','bounded/layouts.csv','bounded/probe.py','bounded/latency.py'))
    with (DIR/'layouts.csv').open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['course','start'])
        wr.writerows(ORDER)
    hashes={p:sha(p) for p in sorted(allfiles)}
    obj=dict(utc=datetime.now(timezone.utc).isoformat(),main=main,film=film,policies=plan,pairs=pairs,
             runner=runner,dreamer=dreamer,sha256=hashes)
    with (DIR/'confirmation.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=1,allow_nan=False)
        f.write('\n')
    verify('confirmation')
    print(obj['utc'],len(hashes),'files',len(plan),'policies',len(SEEDS)*len(ORDER)*sum(map(len,plan.values())),'races')
