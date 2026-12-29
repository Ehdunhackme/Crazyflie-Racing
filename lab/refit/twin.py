"""Export the pose tape. This never opens a live connection."""
from pathlib import Path
import tempfile
from bounded.twin import HOME,read,digest,build

def selected():
    folder=HOME/'refit'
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


def main():
    case,src=selected()
    with tempfile.TemporaryDirectory(prefix='pose-') as tmp:
        out=build(Path(tmp),case,src,'delayed.html')
        target=HOME/'delayed-twin.zip'
        if not target.exists():
            with target.open('xb') as f:f.write(out.read_bytes())
        assert digest(target)==digest(out)
        print(target.name,digest(out))

if __name__=='__main__':main()
