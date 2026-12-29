"""Repeat gate, completion, time and decision totals from the pilot flights."""
from pathlib import Path
from hashlib import sha256
import csv,json,statistics
ROOT=Path('tempo/development/62')
PILOTS=('original','fixed','learned')

def main():
    record=json.loads((ROOT/'record.json').read_text())
    for p,digest in record['sha'].items():
        assert sha256((ROOT/p).read_bytes()).hexdigest()==digest
    for p,digest in json.loads((ROOT/'start.json').read_text())['sha'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==digest
    with (ROOT/'flights.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    with (ROOT/'screen.csv').open(newline='') as f:
        groups=list(csv.DictReader(f))
    scores=json.loads((ROOT/'screen.json').read_text())
    assert len(rows)==2304 and len(groups)==18
    valid=[]
    for pilot in PILOTS:
        raw=[r for r in rows if r['pilot']==pilot]
        cases=[(int(r['base']),int(r['course']),float(r['v']),int(r['gap'])) for r in raw]
        assert len(cases)==len(set(cases))==len(set(r[1] for r in cases))==768
        assert all((j-i)==7211*(l%128) for l,(i,j,_,_) in enumerate(cases))
        assert len(set((k,q) for _,_,k,q in cases))==6
        if not valid:valid=cases
        assert cases==valid
        g=[r for r in groups if r['pilot']==pilot]
        done=[r for r in raw if r['reason']=='1']
        for r in raw:
            assert (r['reason']=='1')==(int(r['gates'])==8)
            assert 0<int(r['time_ms'])<=20000 and int(r['time_ms'])%5==0
        times={r['course']:int(r['time_ms']) for r in done}
        if pilot=='original':ref=times
        changes=[value-ref[j] for j,value in times.items() if j in ref]
        data=scores['pilots'][pilot]
        assert data['n']==len(raw) and data['finish']==len(done)
        assert data['gates']==sum(int(r['gates']) for r in raw)
        assert len(changes)==data['both'] and len(set(ref)-set(times))==data['loss']
        assert len(set(times)-set(ref))==data['gain']
        assert abs(statistics.mean(changes)-data['sharedMs'])<1.e-8
        assert data['lt10']==sum(int(x['lt10']) for x in g)
        assert data['lt10']>=sum(bool(r['min']) and float(r['min'])<.1 for r in raw)
        assert abs(sum(times.values())-1000.*data['time'])<1.
        print(pilot,len(done),data['gates'],round(statistics.mean(times.values()),3),
              round(statistics.mean(changes),3),statistics.median(changes),min(changes),max(changes),
              sum(t<0 for t in changes),sum(t>0 for t in changes),
              sum(t<=8000 for t in times.values()),data['lt10'],min(float(r['min']) for r in raw if r['min']))
    a=scores['pilots']['learned']
    b=scores['pilots']['original']
    assert (a['gates']>=b['gates'] and a['lt10']<=b['lt10']+3 and a['sharedMs']<=-30.)==scores['proceed']

if __name__=='__main__':main()
