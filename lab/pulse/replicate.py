"""Prepare a clean copy for a new simulator build or for a fresh pace fit."""
from pathlib import Path
import argparse,shutil,json,subprocess,sys
from bounded.workcopy import prepare as prior
from .lock import DIR,h,verify,freeze

def setup(mode,dest):
    assert Path.cwd().resolve()==Path(__file__).resolve().parents[1]
    assert not dest.exists() and not dest.is_symlink()
    assert not dest.resolve().is_relative_to(Path.cwd().resolve())
    # Previous observations and policy checkpoints are parents of both modes.
    trial=verify('test')
    root=Path.cwd().resolve()
    sources=set(trial['sha256'])
    sources.update(('crossgate/backend.json','pulse/training.json'))
    if mode=='train':
        # Keep the earlier controllers, development measurements and course
        # split. Exclude every fitted pace head and its validation scores.
        sources=set(verify('training')['sha256'])|{'pulse/training.json','crossgate/backend.json'}
        sources.update(p for p in trial['sha256'] if p.startswith(('steering/','pulse/example/','pulse/test_')))
        sources.add('pulse/checks.json')
        assert not any(p.startswith('pulse/trained/') for p in sources)
    # The reviewer and renderers need the same rim projection used in the film.
    for ext in ('py','md','js'):
        sources.update(x.as_posix() for x in DIR.glob('*.'+ext))
    for name in sources:
        src=Path(name)
        assert (src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(root)
                and not src.is_absolute() and '..' not in src.parts and ':' not in name)
    prior(dest,'score')
    for name in sorted(sources):
        out=dest/name
        if not out.exists():
            out.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(name,out)
        assert h(name)==h(out)
    (dest/DIR/'origin.json').write_text(json.dumps(dict(mode=mode,parent=h(DIR/'test.json')))+'\n')
    if mode=='score':
        shutil.copyfile(DIR/'test.json',dest/DIR/'prior-test.json')
    else:
        assert not (dest/DIR/'trained').exists()
    assert not (dest/DIR/'races').exists() and not (dest/DIR/'test.json').exists()
    print('Copied',len(sources),'additional or checked source files.')

def rebuilt():
    """Bind the identical score protocol to a freshly compiled local binary."""
    from fleet import Fleet
    assert not (DIR/'races').exists() and not (DIR/'test.json').exists()
    parent=json.loads((DIR/'origin.json').read_text())
    assert parent['mode']=='score' and h(DIR/'prior-test.json')==parent['parent']
    doc=verify('prior-test')
    files=list(doc.pop('sha256'))
    doc.pop('utc')
    before=doc.pop('simulator')
    from crossgate.platforms import inputs
    sim=Fleet()
    doc['previousMachine']=doc.pop('machine')
    doc['machine']=inputs(sim)
    after=h(sim.lib._name)
    freeze('test',files,**doc,simulator=after,parent=parent['parent'],previousSimulator=before)
    print('New score run. Same simulator binary as the archived run:',before==after)

def score():
    from .start import main
    rec=verify('test')
    origin=json.loads((DIR/'origin.json').read_text())
    if origin['mode']=='score':
        assert rec['parent']==origin['parent']==h(DIR/'prior-test.json')
    else:
        assert origin['mode']=='train' and 'parent' not in rec
        verify('search')
    from crossgate.platforms import ensure_source
    assert rec['revision']==ensure_source()
    for seed in rec['seeds']:
        subprocess.run([sys.executable,'-B','-u','-m','pulse.start',f'dreamer-{seed}'],check=True)
    main([f'{name}-{s}' for name in rec['plans'] if name!='dreamer' for s in rec['seeds']])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','score','bind','run'])
    p.add_argument('path',nargs='?',type=Path)
    a=p.parse_args()
    if a.action in ('train','score'):
        if a.path is None:p.error('Choose a new sibling folder')
        setup(a.action,a.path)
    elif a.action=='bind':rebuilt()
    else:score()
