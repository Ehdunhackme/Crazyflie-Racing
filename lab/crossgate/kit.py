"""Extend the offline kit with actual selected models, no race logs."""
from pathlib import Path
import hashlib,zipfile,json
from bounded.configure import imports
from .seal import DIR,verify,h
from .play import read

def digest(payload):return hashlib.sha256(payload).hexdigest()

def build():
    lock=verify('test')
    with zipfile.ZipFile('fly-all.zip') as src:
        names={name:src.read(name) for name in src.namelist() if name!='SHA256SUMS'}
        assert len(src.read('SHA256SUMS').splitlines())==len(names)
        for line in src.read('SHA256SUMS').decode().splitlines():
            check,k=line.split('  ',1)
            assert digest(names[k])==check
    # The original import walker skips "from . import scale" in observer.py.
    # Package that runtime dependency explicitly and verify its test digest.
    scripts=imports(['crossgate/play.py','crossgate/scale.py'])
    assert 'crossgate/scale.py' in lock['sha256'] and 'crossgate/scale.py' in scripts
    scripts.add('crossgate/__init__.py')
    for f in lock['runner']:
        if f.startswith('crossgate/trained/') and f.endswith('.pt'):scripts.add(f)
    assert len([x for x in scripts if x.endswith('.pt')])==10
    for key in sorted(scripts):
        p=Path(key)
        assert not p.is_absolute() and '..' not in p.parts and not p.is_symlink()
        if key in lock['sha256']:assert h(p)==lock['sha256'][key]
        d=p.read_bytes()
        if key in names:assert names[key]==d
        else:names[key]=d
    names['README.md']+=b'\n'+(DIR/'FLY.md').read_bytes()
    names['crossgate/play.json']=(json.dumps(dict(settings=read(),manifest=h(DIR/'test.json')),indent=1)+'\n').encode()
    tmp=Path('fly-cross.tmp')
    lines=[]
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as out:
        for k,d in sorted(names.items()):
            lines.append(digest(d)+'  '+k+'\n')
            out.writestr(k,d)
        out.writestr('SHA256SUMS',''.join(lines))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(lines)+1
        for line in z.read('SHA256SUMS').decode().splitlines():
            check,key=line.split('  ',1)
            assert digest(z.read(key))==check
    print(len(lines),'files',tmp.stat().st_size,'bytes')
    tmp.replace('fly-cross.zip')

if __name__=='__main__':build()
