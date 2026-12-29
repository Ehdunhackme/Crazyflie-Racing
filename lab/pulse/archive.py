"""Package this experiment only, including failed pilots and per-start logs."""
from pathlib import Path
import hashlib,json,sys,zipfile
from .audit import check
from .lock import DIR,h,verify

TARGET=Path('pulse.zip')
INVENTORY='PULSE-SHA256SUMS'
LOCKS=('training','search','test')
ROOTS=('pulse/','tempo/','steering/')

def files():
    base=Path.cwd().resolve()
    table={}
    for p in sorted(p for k in ROOTS for p in Path(k).rglob('*')):
        if not p.is_file() or p.suffix not in {'.py','.md','.json','.csv','.pt','.js'}:continue
        assert not p.is_symlink() and base in p.resolve().parents
        name=p.as_posix()
        assert name.isascii() and not {' ',':','\\'}&set(name) and '..' not in name
        assert name not in table
        table[name]=h(p)
    return table

def checkzip(file=TARGET):
    with zipfile.ZipFile(file) as z:
        entries=z.namelist()
        record=z.read(INVENTORY).decode('utf8').splitlines()
        assert len(entries)==len(record)+1==len(set(entries))
        hashes={}
        for line in record:
            digest,k=line.split('  ',1)
            assert k.startswith(ROOTS) and '..' not in k and ':' not in k and '\\' not in k
            with z.open(k) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,k
            hashes[k]=digest
        assert set(entries)==set(hashes)|{INVENTORY}
        for label in LOCKS:
            doc=json.loads(z.read('pulse/'+label+'.json'))
            for name,old in doc['sha256'].items():
                if name.startswith(ROOTS):assert hashes[name]==old,name
        print(len(record),'files',file.stat().st_size,'bytes')
        return hashes

def build():
    check(full=True)
    for label in LOCKS:verify(label)
    manifest=verify('test')
    for name in ('decisions.json','visibility.json','visibility.csv','example/case.json','fits.csv','checks.json','value.py','results.json','compute.json','article.json','README.md','latency.csv',
                 'optics-demo.json','figure.json','optics.py','figure.py','scene.py','ring.js','pace_movie.js',
                 'demo/example.json','FLY.md','test.json','panels.csv','pairs.csv','by-seed.csv','sectors.csv'):
        assert (DIR/name).is_file(),name
    for ext in ('csv','json'):
        assert len(list((DIR/'races').glob('*.'+ext)))==len(manifest['plans'])*5
        assert len(list((DIR/'decisions').glob('*.'+ext)))==15
    for sub in ('demo','miss'):
        d=DIR/sub
        if d.exists():
            data=json.loads((d/'example.json').read_text(encoding='utf8'))
            assert set(data['records'])|{'example'}=={p.stem for p in d.glob('*.json')}
            trace=json.loads((DIR/('optics-'+sub+'.json')).read_text(encoding='utf8'))
            clip=json.loads((d/'pulse.json').read_text(encoding='utf8'))
            assert trace['test']==h(DIR/'test.json') and trace['replay']==h(d/'pulse.json')
            assert [f['camera'] for f in trace['frames']]==clip['images']
            assert len(trace['frames'])==len(clip['commands'])
    figure=json.loads((DIR/'figure.json').read_text(encoding='utf8'))
    assert not figure['fixture'] and figure['source']==h(DIR/'optics-demo.json')
    assert figure['flight']==h(DIR/'demo'/'pulse.json')
    allfiles=files()
    temp=TARGET.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in allfiles:z.write(name,name)
        z.writestr(INVENTORY,''.join(key+'  '+name+'\n' for name,key in allfiles.items()))
    assert checkzip(temp)==allfiles
    temp.replace(TARGET)

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:checkzip()
    elif sys.argv[1:]:raise SystemExit('usage: python -m pulse.archive [--verify]')
    else:build()
