"""Recreate training or scoring in an empty folder, leaving the archive alone.

Run from a clean extraction with the result archives. Inputs are copied
as regular files. The working directory must not already exist.
"""
import argparse,json,shutil
from pathlib import Path
from .lock import verify,sha

def prepare(dest,task):
    base=Path.cwd().resolve()
    assert base==Path(__file__).resolve().parents[1]
    dest=dest.resolve()
    if dest.exists() or dest.is_symlink() or dest==base or base.is_relative_to(dest):
        raise ValueError('Choose a new output folder.')
    lock=verify('confirmation')
    source=set(lock['sha256'])
    if task=='train':
        # No trained follow-up weights or selections in a new fitting run.
        source={p for p in source if not p.startswith(('bounded/','branches/'))}
        source.update(json.loads(Path('frozen.json').read_text())['sha256'])
        source.add('branches/pilot/imitate-62/residual.pt')
        source.add('bounded/profiles.json')
        source.update(verify('profiles')['sha256'])
        # Development snapshots are used by tests, never as an initial state
        # for the formal warm-up fits.
        source.update(str(p.as_posix()) for p in Path('branches/pilot/swift-imitate-joint-62').glob('*.pt'))
    else:
        source.add('bounded/confirmation.json')
        source.update(('bounded/signals.json','branches/signals.json'))
        source.update(p.as_posix() for p in Path('branches/held').glob('joint-*.*') if p.suffix in ('.json','.csv'))
    for folder in ('bounded','branches'):
        for p in Path(folder).iterdir():
            if p.suffix in ('.md','.cpp','.py','.css','.js'):source.add(p.as_posix())
    for pattern in ('*.py','assets/*','preview/reserve.csv','preview/gradient-screen.csv','observations.csv',
            'range-test.csv','historical-small.csv','historical-large.csv','launch-diagnostic.csv',
            'flight-6*/*.csv','motion-6*/*.csv','ppo-6*/*.csv','preview/safety/*.csv','sensitivity/*.csv',
            'camera.h','race.cpp','rigid.cpp','quad.xml','README.md','run-record.json'):
        source.update(p.as_posix() for p in Path('.').glob(pattern) if p.is_file())
    for name in sorted(source):
        p=Path(name)
        assert p.is_file() and not p.is_symlink(),name
        assert not p.is_absolute() and '..' not in p.parts and p.resolve().is_relative_to(base)
    dest.mkdir(parents=True)
    for name in sorted(source):
        p=dest/name
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(name,p)
        if name in lock['sha256']:assert sha(p)==lock['sha256'][name]
    assert not (dest/'bounded'/'races').exists()
    if task=='train':assert not (dest/'bounded'/'fit.json').exists() and not (dest/'branches'/'warm').exists()
    print('Copied',len(source),'files for',task)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['score','train'])
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    prepare(args.dest,args.task)
