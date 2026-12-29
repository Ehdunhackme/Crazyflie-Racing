"""Self-contained file manifests for the branch training and race protocol."""
from datetime import datetime,timezone
import json
from pathlib import Path
from refit.locks import h
from tempo.layout import LEARN,STOP,CONDITIONS,SEEDS,check
from crossgate.options import FAMILIES

DIR=Path("pulse")

def verify(name,only=None):
    obj=json.loads((DIR/f'{name}.json').read_text(encoding='utf8'))
    src=obj['sha256']
    for path in src if only is None else only:
        if h(path)!=src[path]:raise ValueError(f'{path} changed')
    return obj

def freeze(name,paths,**extra):
    hashed={p.as_posix():h(p) for p in sorted(set(map(Path,paths)))}
    result=dict(utc=datetime.now(timezone.utc).isoformat(),sha256=hashed,**extra)
    with (DIR/f'{name}.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,indent=1,allow_nan=False)
        f.write('\n')
    verify(name)
    print(name,result['utc'],len(hashed),'files')

def training():
    from bounded.configure import imports
    from refit.locks import verify as previous
    from tempo.check_flights import main as confirm
    from crossgate.platforms import inputs
    from branches.sim import branch_path
    from fleet import Fleet
    check()
    confirm()
    base=previous("test")
    sim=Fleet()
    assert inputs(sim)==base["machine"] and h(sim.lib._name)==base["simulator"]
    origin=Path('tempo/development/62/start.json')
    assert h(branch_path())==json.loads(origin.read_text())['fork']
    assert not (DIR/'trained').exists()
    files={'refit/test.json',*base['sha256']}
    files.update(p.as_posix() for p in Path("tempo").rglob("*") if p.is_file() and
                 p.suffix in {'.py','.pt','.csv','.json','.md'})
    files.update(imports(['pulse/fit.py','pulse/confirm_fit.py','pulse/lock.py','tempo/check.py']))
    files.update(('pulse/__init__.py','pulse/TRAINING.md'))
    freeze("training",files,actors=FAMILIES,seeds=SEEDS,learn=LEARN,early=STOP,pattern=CONDITIONS,
           branch=h(branch_path()),machine=inputs(sim),simulator=base['simulator'])

if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        if arg=='--train':training()
        else:
            doc=verify(arg)
            print(arg,doc['utc'],len(doc['sha256']),'files unchanged')
