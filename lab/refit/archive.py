"""Package this experiment only, including failed pilots and per-start logs."""
from pathlib import Path
import hashlib,json,sys,zipfile
from .audit import check
from .locks import DIR,h,verify

TARGET=Path('refit.zip')
INVENTORY='REFIT-SHA256SUMS'
LOCKS=('training','diagnostic','search','test')

def files():
    base=DIR.resolve()
    table={}
    for p in sorted(DIR.rglob('*')):
        if p.name=='DRAFT_PROTOCOL.md' or not p.is_file() or p.suffix not in {'.py','.md','.json','.csv','.pt'}:continue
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
            assert k.startswith('refit/') and '..' not in k and ':' not in k and '\\' not in k
            with z.open(k) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,k
            hashes[k]=digest
        assert set(entries)==set(hashes)|{INVENTORY}
        for label in LOCKS:
            doc=json.loads(z.read('refit/'+label+'.json'))
            for name,old in doc['sha256'].items():
                if name.startswith('refit/'):assert hashes[name]==old,name
        print(len(record),'files',file.stat().st_size,'bytes')
        return hashes

def build():
    check(full=True)
    for label in LOCKS:verify(label)
    manifest=verify('test')
    for name in ('forecasts.json','results.json','compute.json','article.json','README.md','latency.csv',
                 'demo/example.json','FLY.md','test.json','panels.csv','pairs.csv','by-seed.csv','sectors.csv'):
        assert (DIR/name).is_file(),name
    for ext in ('csv','json'):
        assert len(list((DIR/'races').glob('*.'+ext)))==len(manifest['plans'])*5
    for sub in ('demo','miss'):
        d=DIR/sub
        if d.exists():
            data=json.loads((d/'example.json').read_text(encoding='utf8'))
            assert set(data['records'])|{'example'}=={p.stem for p in d.glob('*.json')}
    allfiles=files()
    temp=TARGET.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in allfiles:z.write(name,name)
        z.writestr(INVENTORY,''.join(key+'  '+name+'\n' for name,key in allfiles.items()))
    assert checkzip(temp)==allfiles
    temp.replace(TARGET)

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:checkzip()
    elif sys.argv[1:]:raise SystemExit('usage: python -m refit.archive [--verify]')
    else:build()
