"""Local timestamped manifests for the numerical update."""
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
from crossgate.seal import h
from .layouts import SEEDS,DIAGNOSTIC,check

DIR=Path('refit')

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

def train():
    from crossgate.seal import verify as previous
    check()
    old=previous('diagnostic')
    src=['crossgate/diagnostic.json',*old['sha256']]
    # The preceding forecast study froze dictionaries of tracks and fits.
    src.extend(['crossgate/pilot.py','crossgate/fit.py','crossgate/observer.py',
                'crossgate/prefixes.py','crossgate/scale.py','observations.pt'])
    assert not (DIR/'trained').exists()
    src.extend(DIR/f for f in ('__init__.py','geometry.py','gain.py','fit.py','screen.py',
        'test_geometry.py','test_stream.py','stream.py','locks.py','layouts.py',
        'READING.md','GAIN.md','PROTOCOL.md','validation-62.csv'))
    src.extend((DIR/'pilot'/'62').glob('*'))
    freeze('training',src,seeds=SEEDS,steps=1600,batch=512)

def evaluate():
    src=[DIR/'training.json',*verify('training')['sha256']]
    src.extend(DIR/f for f in ('forecast.py','stats.py'))
    assert not (DIR/'forecast').exists()
    for seed in SEEDS:
        path=DIR/'trained'/str(seed)
        with (path/'curve.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        assert [int(r['step']) for r in rows]==list(range(200,1601,200))
        with (path/'validation.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==3*7*6 and {r['name'] for r in rows}=={'learned','shared','history'}
        src.extend(path/t for t in ('curve.csv','model.pt','validation.csv'))
    freeze('diagnostic',src,blocks=DIAGNOSTIC,seeds=SEEDS)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--train']:train()
    elif sys.argv[1:]==['--diagnostic']:evaluate()
    else:
        for name in sys.argv[1:]:print(name,verify(name)['utc'])
