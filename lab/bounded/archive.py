"""Assemble only the follow-up sources and measurements. No executables."""
from pathlib import Path
from hashlib import file_digest
import json,sys,zipfile

DIRECTORY=Path(__file__).resolve().parent
ROOT=DIRECTORY.parent
TARGET=ROOT/'confirmation.zip'
INVENTORY='CONFIRMATION-SHA256SUMS'

def digest(stream):return file_digest(stream,'sha256').hexdigest()

def files():
    # Explicit source trees and file types, independent of the OS. The shared
    # observer, simulator and first study are in experiments.zip/policies.zip.
    source=('*.py','*.md','*.json','*.csv')
    paths=set()
    for directory,patterns in [
        ('bounded',(*source,'pair.css','player.js','training/*.csv','races/*.csv','races/*.json','demo/*.json')),
        ('branches',(*source,'fork.cpp','pilot/*.csv','pilot/*/*.pt','pilot/*/*.csv','pilot/*/*.json',
          'warm/*/*.pt','warm/*/*.json','warm/*/*.csv','trained/*/*.pt','trained/*/*.csv','trained/*/*.json',
          'held/*.csv','held/*.json'))]:
        for pattern in patterns:
            for p in (ROOT/directory).glob(pattern):
                assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT)
                name=p.relative_to(ROOT).as_posix()
                assert ' ' not in name and ':' not in name and '..' not in name
                paths.add(name)
    return sorted(paths)

def read(path):return json.loads((ROOT/path).read_text(encoding='utf8'))

def sanity(paths):
    from .audit import check
    from .lock import verify
    check(full=True)
    lock=verify('confirmation')
    assert set(lock['film'])=={p.stem for p in (DIRECTORY/'demo').glob('*.json')}
    assert len(list((DIRECTORY/'races').glob('*.csv')))==5*len(lock['policies'])
    for name in ('fit','feedback','actors','warm','m_updates','signals','m_select','l_select','profiles','preview','nomination','confirmation'):
        spec=verify(name)
        for f in spec['sha256']:
            if f.startswith(('branches/','bounded/')):assert f in paths,f
    for f in ('bounded/README.md','bounded/CONFIRMATION.md','bounded/results.json','bounded/compute.json',
              'bounded/article.json','bounded/panels.csv','bounded/sectors.csv','bounded/pairs.csv','bounded/by-seed.csv','bounded/latency.csv',
              'bounded/latency.json','bounded/example.json','branches/nominate.csv','branches/preview-selection.csv',
              'branches/signals.json','bounded/failures.json'):
        assert f in paths,f

def checkzip(archive=TARGET):
    with zipfile.ZipFile(archive) as z:
        record=z.read(INVENTORY).decode().splitlines()
        assert len(record)+1==len(z.namelist())==len(set(z.namelist()))
        for line in record:
            h,name=line.split('  ',1)
            assert name.startswith(('bounded/','branches/')) and '..' not in name
            with z.open(name) as f:assert digest(f)==h,name
        print(len(record),'verified entries',archive.stat().st_size,'bytes')

def build():
    allfiles=files()
    sanity(allfiles)
    manifest=[]
    tmp=TARGET.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in allfiles:
            p=ROOT/name
            with p.open('rb') as f:manifest.append(digest(f)+'  '+name+'\n')
            z.write(p,name)
        z.writestr(INVENTORY,''.join(manifest))
    checkzip(tmp)
    tmp.replace(TARGET)

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:checkzip()
    elif sys.argv[1:]:raise SystemExit('usage: python -m bounded.archive [--verify]')
    else:build()
