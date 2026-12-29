"""One small CPU simulator with the first study and the paired replay."""
from pathlib import Path
import zipfile,json,hashlib
from .lock import verify,sha

def build():
    spec=verify('confirmation')
    chosen=json.loads(Path('branches/nominated.json').read_text())['board']
    main=spec['main']
    assert chosen['ours']['chosen']==main
    models=list(dict.fromkeys([main,'ppoactor','bpttactor','mpc','joint','previous',
                                chosen['bptt']['chosen'],chosen['ppo']['chosen']]))
    with zipfile.ZipFile('fly.zip') as before:
        assert before.testzip() is None
        names={name:before.read(name) for name in before.namelist() if name!='SHA256SUMS'}
        for line in before.read('SHA256SUMS').decode().splitlines():
            h,k=line.split('  ',1)
            assert hashlib.sha256(names[k]).hexdigest()==h
    added=list(spec['runner'])+['bounded/player.py','bounded/pair.css','bounded/player.js']
    for item in added:
        p=Path(item)
        assert p.is_file() and not p.is_symlink()
        assert not p.is_absolute() and '..' not in p.parts
        if item in spec['sha256']:assert sha(p)==spec['sha256'][item]
        if item in names:assert names[item]==p.read_bytes()
        else:names[item]=p.read_bytes()
    extra=Path('bounded/FLY.md').read_text(encoding='utf8')
    names['README.md']+=('\n'+extra.replace('MODEL_NAMES',' '.join(models))+'\n').encode()
    # The note exposes the selected roles and the parent hash without
    # copying the archives of training states and pilot experiments.
    names['selection.json']=(json.dumps(dict(main=main,manifest=sha('bounded/confirmation.json'),
            choices={k:r['chosen'] for k,r in chosen.items()}),indent=1)+'\n').encode()
    path=Path('fly-all.tmp')
    records=[]
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for key,payload in sorted(names.items()):
            records.append(hashlib.sha256(payload).hexdigest()+'  '+key+'\n')
            z.writestr(key,payload)
        z.writestr('SHA256SUMS',''.join(records))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(records)+1
        for row in z.read('SHA256SUMS').decode().splitlines():
            h,k=row.split('  ',1)
            assert hashlib.sha256(z.read(k)).hexdigest()==h
    print(len(records),'files',path.stat().st_size,'bytes',models)
    path.replace('fly-all.zip')
if __name__=='__main__':build()
