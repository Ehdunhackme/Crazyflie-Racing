"""Local, exclusive manifests. The archive does not include machine paths."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
DIR=Path('crossgate')
def h(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(label,scope=None):
    doc=json.loads((DIR/(label+'.json')).read_text(encoding='utf8'))
    files=doc['sha256']
    for path in files if scope is None else scope:
        if h(path)!=files[path]:raise ValueError('changed '+path)
    return doc

def commit(label,paths,**meta):
    files={str(Path(p).as_posix()):h(p) for p in sorted(set(map(Path,paths)))}
    obj=dict(utc=datetime.now(timezone.utc).isoformat(),sha256=files,**meta)
    with (DIR/(label+'.json')).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(obj,stream,indent=1,allow_nan=False)
        stream.write('\n')
    print(label,len(files),obj['utc'])
    verify(label)

def training():
    from .layouts import check
    check()
    src=['observations.pt','observations.csv','world.py','fleet.py',
         *(f'gate-320-{s}.pt' for s in range(162,167))]
    src.extend(DIR/f for f in ('__init__.py','fit.py','test_scale.py','scale.py','test_observer.py',
        'prefixes.py','observer.py','READING.md','PROTOCOL.md','seal.py','layouts.py'))
    for run in ('check','trial','depth'):
        for ext in ('csv','pt'):
            src.extend((DIR/run).rglob('*.'+ext))
    assert not (DIR/'trained').exists()
    commit('readout',src,steps=3600,seeds=list(range(62,67)),modes=['shared','isolated'])

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['training']:training()
    else:
        for label in sys.argv[1:]:print('verified',label,verify(label)['utc'])
