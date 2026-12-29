"""Export a recorded flight as a Cyberwave Playground twin without connecting."""
import argparse,hashlib,json,tempfile,zipfile
from pathlib import Path
from race_twin import HOME,export
from verify_twin import verify
from test_playground import run

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def selected(shared):
    folder=HOME/('crossgate' if shared else 'bounded')
    doc=read(folder/('demo/example.json' if shared else 'example.json'))
    manifest=folder/('test.json' if shared else 'confirmation.json')
    key=doc['primary']
    assert read(manifest)['main']==key
    path=folder/'demo'/(key+'.json')
    film=read(path)
    record=doc['records'][key]
    assert film['controller']==record['mode']==key
    assert film['policy']==int(record['seed'])==doc['seed']
    assert film['seed']==int(record['course'])==doc['course']
    assert film['start']==int(record['start'])==doc['start']
    assert film['speed']==float(record['speed'])==2 and film['span']==int(record['gap'])==16
    assert int(record['gates'])==8 and int(record['result'])==1
    assert abs(film['motion'][-1][0]-float(record['time']))<1e-6
    assert doc['rank']==(doc['candidates']+1)//2
    return film,dict(manifest=digest(manifest),flight=digest(path),method=key,rank=doc['rank'],finishes=doc['candidates'])

def build(folder,film,source,page):
    export(film,folder)
    info=folder/'replay.json'
    meta=read(info)
    meta.update(source)
    info.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    verify(film,folder)
    run(folder)
    script=HOME/'playground.py'
    (folder/script.name).write_bytes(script.read_bytes())
    text=(HOME/'PLAYGROUND.md').read_text(encoding='utf8')
    assert 'standalone replay.html' in text
    text=text.replace('standalone replay.html','standalone '+page)
    text=text.replace('median successful flight','lower median successful flight by time')
    text=text.replace('## Local check',f"Course {meta['course']}, policy seed {meta['policy']}, {meta['finish']:.3f} s. The camera gap runs from {meta['start']:.1f} to {meta['end']:.1f} s.\n\n## Local check")
    (folder/'PLAYGROUND.md').write_text(text,encoding='utf8',newline='\n')
    fields=('PLAYGROUND.md','playground.py','race-twin.zip','replay.json','joints.csv')
    out=folder/'scene.zip'
    with zipfile.ZipFile(out,'w') as z:
        for name in fields:
            it=zipfile.ZipInfo(name,(2026,12,28,0,0,0))
            z.writestr(it,(folder/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and z.namelist()==list(fields)
        for name in fields:assert z.read(name)==(folder/name).read_bytes()
    return out

def main(shared=False,check=False):
    with tempfile.TemporaryDirectory() as tmp:
        if check:
            case=read(HOME/'cases.json')[0]
            build(Path(tmp),case,{},'replay.html')
            for name in ('joints.csv','race-twin.zip'):
                assert digest(Path(tmp)/name)==digest(HOME/'playground'/name)
            print('Control asset reproduced.')
            return
        case,src=selected(shared)
        out=build(Path(tmp),case,src,'shared.html' if shared else 'compete.html')
        target=HOME/('shared-twin.zip' if shared else 'paired-twin.zip')
        if not target.exists():
            with target.open('xb') as f:f.write(out.read_bytes())
        assert digest(target)==digest(out)
        print(target.name,digest(out))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shared',action='store_true')
    p.add_argument('--check',action='store_true')
    main(**vars(p.parse_args()))
