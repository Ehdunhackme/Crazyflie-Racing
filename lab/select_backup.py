"""Choose the one stress-test override by the same validation tie breaks.

Candidates differ only when the current gate is unobserved or poorly
constrained by the available detection history. Leave primary scoring alone.
"""
from pathlib import Path
import csv,json,collections
def rank():
    expected={(seed,base,z) for seed,base in [
        (62,1140000000),(63,1150000000),(64,1142000000),(65,1144000000),(66,1146000000)
    ] for z in (16,20,32,40)}
    data=collections.defaultdict(dict)
    for row in csv.DictReader(Path('backup-dev.csv').open()):
        key=tuple(int(row[k]) for k in ('seed','base','gap'))
        dest=data[row['mode']]
        assert key in expected and key not in dest
        assert 8*int(row['finish'])<=int(row['gates'])<=8*128
        assert 0<=int(row['lost'])<=int(row['used'])<=128
        assert float(row['elapsed'])>0
        dest[key]=row
    assert set(data)=={'basic','drift','recover','strict'}
    result={}
    for name,rows in data.items():
        assert set(rows)==expected
        def group(gaps):
            items=[row for (_,_,g),row in rows.items() if g in gaps]
            n=len(items)*128
            total=lambda k:sum(int(row[k]) for row in items)
            return dict(n=n,passed=total('gates'),finished=total('finish'),
                seconds=sum(float(r['finish_sum']) for r in items)/total('finish'),
                elapsed=sum(float(r['elapsed']) for r in items))
        result[name]=dict(regular=group({16,20}),long=group({32,40}),all=group({16,20,32,40}))
    def key(name):
        d=result[name]
        return (d['regular']['passed'],d['regular']['finished'],d['long']['passed'],
                d['long']['finished'],-d['all']['seconds'])
    order=sorted(('drift','recover','strict'),key=key,reverse=True)
    return dict(name=order[0],order=order,records=result)
if __name__=='__main__':
    result=rank()
    print(result['name'])
    for k,v in result['records'].items():
        print(k,v['regular']['finished'],v['long']['finished'],v['all']['passed'],round(v['all']['seconds'],4))
    dest=Path('backup.json')
    if dest.exists():assert result==json.loads(dest.read_text())
    else:
        assert not Path('frozen.json').exists()
        dest.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
