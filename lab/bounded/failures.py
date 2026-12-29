"""Where did the registered pilot actually lose races?

Summarize all layouts, not only the ones used in a filmed example. A delay
after a blackout alone cannot tell us whether an outage caused a crash.
"""
from collections import Counter
import csv,json
from .lock import sha,verify
from .split import SEEDS,GRID
from .metrics import DIR,RACES,N

def rows(name,query):
    for seed in SEEDS:
        f=RACES/f'{name}-{seed}.csv'
        assert sha(f)==json.loads(f.with_suffix('.json').read_text())['digest']
        with f.open(newline='') as h:
            for row in csv.DictReader(h):
                cell=float(row['speed']),int(row['gap'])
                if cell!=query:continue
                assert row['mode']==name and int(row['seed'])==seed
                margin=row['miss_margin']
                t=float(row['time'])
                start=int(row['start'])/10
                yield dict(mode=name,seed=seed,course=int(row['course']),peak=cell[0],gap=cell[1]/10,
                    result=int(row['result']),passed=int(row['gates']),time=t,start=start,
                    when=('none' if cell[1]==0 else 'before' if t<=start else
                           'during' if t<=start+cell[1]/10 else 'after'),
                    margin=float(margin) if margin else None)

def entry(trials):
    assert len(trials)==N*len(SEEDS)
    fails=[r for r in trials if r['result']!=1]
    hits=[r for r in fails if r['result']==3]
    return dict(failed=len(fails),unique=len({r['course'] for r in fails}),
        reasons=dict(Counter(r['result'] for r in fails)),
        when=dict(Counter(r['when'] for r in fails)),missed=len(hits),
        planes=dict(Counter(r['passed']+1 for r in hits)),
        maxShortfall=-min((r['margin'] for r in hits),default=0.))

def pick(examples,label):
    def key(r):
        score=r['margin'] if label==3 else r['time']
        return score,r['course'],r['seed']
    group=sorted([r for r in examples if r['result']==label],key=key)
    return group[(len(group)-1)//2] if group else None

def same_case(row,modes):
    v=row['peak']
    g=round(row['gap']*10)
    sid=row['course'],row['seed']
    record={}
    for mode,grid in modes.items():
        if [v,g] not in grid:continue
        f=RACES/f"{mode}-{sid[1]}.csv"
        assert sha(f)==json.loads(f.with_suffix('.json').read_text())['digest']
        with f.open(newline='') as stream:
            paired,=[r for r in csv.DictReader(stream) if (int(r['course']),int(r['seed']))==sid
               and (float(r['speed']),int(r['gap']))==(v,g)]
        assert int(paired['start'])==round(10*row['start'])
        record[mode]=[int(paired['result']),int(paired['gates']),float(paired['time'])]
    return record

def report():
    spec=verify('confirmation')
    main=spec['main']
    data=json.loads((DIR/'results.json').read_text())
    assert spec['main']==data['main'] and data['digest']==sha(DIR/'confirmation.json')
    choices={}
    studies=[]
    for index,key in enumerate(GRID):
        v,g=key
        scores=data['panels'][index]['scores']
        out={}
        for m in scores:
            items=list(rows(m,key))
            out[m]=entry(items)
            assert out[m]['failed']==scores[m]['n']-scores[m]['finished']
            assert out[m]['missed']==scores[m]['missed']
            if m==main:
                for k in (3,2,4):
                    if k in choices:continue
                    row=pick(items,k)
                    if row is not None:
                        choices[k]=dict(flight=row,comparison=same_case(row,spec['policies']))
        studies.append(dict(speed=v,gap=g/10,methods=out))
    return dict(method=main,example=choices,panels=studies)
if __name__=='__main__':
    info=report()
    (DIR/'failures.json').write_text(json.dumps(info,allow_nan=False,indent=1)+'\n')
    print('Nominee',info['method'])
    for cell in info['panels']:
        print(cell['speed'],cell['gap'],cell['methods'][info['method']])
    for entry in info['example'].values():print(entry['flight'])
