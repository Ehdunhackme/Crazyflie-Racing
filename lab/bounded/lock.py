"""Hash the training, selection and scoring artifacts before use."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
DIR=Path('bounded')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify(rel='fit'):
    manifest=json.loads((DIR/(rel+'.json')).read_text(encoding='utf-8'))
    for p,digest in manifest['sha256'].items():
        if sha(p)!=digest:raise ValueError('changed '+p)
    return manifest

def freeze(rel,files):
    hashes={str(Path(f).as_posix()):sha(f) for f in sorted(set(Path(t) for t in files))}
    stamp=datetime.now(timezone.utc).isoformat()
    dst=DIR/(rel+'.json')
    with dst.open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(utc=stamp,sha256=hashes),f,indent=1)
        f.write('\n')
    print('locked',len(hashes),rel,stamp)
    verify(rel)

def frozen_fit():
    parent=json.loads(Path('frozen.json').read_text(encoding='utf-8'))['sha256']
    for p,digest in parent.items():
        if sha(p)!=digest:raise ValueError('changed parent file '+p)
    sources=['frozen.json',*(DIR/f for f in (
        '__init__.py','planner.py','box.py','development.py','split.py','learn.py',
        'NOTES.md','PROTOCOL.md','test_box.py','test_learn.py','check.py','lock.py'))]
    for actor in ('flight','ppo','motion'):
        for seed in range(62,67):
            sources.extend(f'{actor}-{seed}/{f}' for f in ('actor.pt','selected.npy','validation.csv'))
    for key in ('camera-best.pt','quad.xml','race.cpp','camera.h','rigid.cpp','feedback.py','pilot.py',
                'racer.py','world.py','fleet.py','course.py','arrival.py','confidence.csv','spacing.py',
                'chosen.json','governor.py','replay.py','refine.py','variants.py','confidence_model.py'):
        sources.append(key)
    sources.extend(f'gate-320-{s}.pt' for s in range(162,167))
    freeze('fit',sources)
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='fit':frozen_fit()
    else:
        for rel in (sys.argv[1:] or ['fit']):
            print('verified',rel,verify(rel)['utc'])
