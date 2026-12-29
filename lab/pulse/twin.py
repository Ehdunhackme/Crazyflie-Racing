"""Export the pose tape. This never opens a live connection."""
from pathlib import Path
import tempfile,zipfile,subprocess,sys
from bounded.twin import HOME,read,digest,build

def selected():
    folder=HOME/'pulse'
    doc=read(folder/'demo/example.json')
    manifest=folder/'test.json'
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


def with_viewer(scene,viewer,folder):
    """Bundle an offline fallback that replays exactly the same flight."""
    from bounded.player import packed
    from bounded.capture import confirm
    base=HOME/'pulse/demo'
    data=read(base/'example.json')
    runs=[]
    for name,r in data['records'].items():
        flight=read(base/(name+'.json'))
        confirm(flight,r)
        assert flight['label']==data['titles'][name]
        runs.append(flight)
    rendered=viewer.read_text(encoding='utf8')
    assert packed(runs) in rendered
    trace=read(HOME/'pulse/optics-demo.json')
    assert trace['replay']==digest(base/'pulse.json')
    import json
    markers=[f['first']['center'] for f in trace['frames']]
    assert 'id="predicted"' in rendered
    assert 'planes[0].prediction='+json.dumps(markers,separators=(',',':'))+';' in rendered
    out=folder/'portable.zip'
    with zipfile.ZipFile(scene) as original,zipfile.ZipFile(out,'x') as bundle:
        for entry in original.infolist():bundle.writestr(entry,original.read(entry.filename))
        it=zipfile.ZipInfo(viewer.name,(2026,12,28,0,0,0))
        bundle.writestr(it,viewer.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as bundle:
        assert bundle.testzip() is None and bundle.read('pace.html')==viewer.read_bytes()
        assert not any('/' in w or chr(92) in w or ':' in w or '..' in w for w in bundle.namelist())
        dest=folder/'verification'
        bundle.extractall(dest)
    subprocess.run([sys.executable,'-I','-B','playground.py'],cwd=dest,check=True)
    return out

def main():
    case,src=selected()
    with tempfile.TemporaryDirectory(prefix='pose-') as tmp:
        scene=build(Path(tmp),case,src,'pace.html')
        out=with_viewer(scene,HOME/'pace.html',Path(tmp))
        target=HOME/'pace-twin.zip'
        if not target.exists():
            with target.open('xb') as f:f.write(out.read_bytes())
        assert digest(target)==digest(out)
        print(target.name,digest(out))

if __name__=='__main__':main()
