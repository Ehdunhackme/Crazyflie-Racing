"""One decision per family shared by all five policies. Validation only."""
from pathlib import Path
import csv,json,math
from course import SEEDS

SCENARIO=(2.,16)
def summary(rows):
    values={}
    for k in ('finish','gates','time','n','bounds','miss','decisions','lt05','lt10','lt20'):
        t=sum(float(r[k]) for r in rows)
        assert math.isfinite(t)
        values[k]=t if k=='time' else int(t)
    values['mean']=values['time']/max(1,values['finish'])
    values['worst']=min(float(r['min']) for r in rows)
    values['p01ByBlock']=sum(float(r['p01']) for r in rows)/len(rows)
    return values

def rank(r):
    p,a=r['primary'],r['all']
    # Keep the two strata and their denominators explicit. Do not select on
    # simulated clearance labels or on a lucky choice of seed.
    return (-p['gates'],-p['finish'],-a['gates'],-a['finish'],p['mean'],a['mean'],r['candidate'])

def choose(file,models,options):
    with Path(file).open(newline='') as f:rows=list(csv.DictReader(f))
    expected=[(m,opt,seed,b,v,q) for m,arms in models.items() for opt in arms for seed in SEEDS for b,v,q in options]
    seen=[]
    for row in rows:
        rc=(row['mode'],row['candidate'],int(row['seed']),int(row['base']),float(row['speed']),int(row['gap']))
        seen.append(rc)
        n,g,k=[int(row[key]) for key in ('n','gates','finish')]
        assert n==128 and 8*k<=g<=7*n+k and int(row['miss'])+int(row['bounds'])<=n-k
        assert all(math.isfinite(float(z)) for name,z in row.items() if name not in ('mode','candidate'))
    assert expected==seen and len(set(seen))==len(expected),(len(expected),len(seen))
    board={}
    for m,arms in models.items():
        table=[]
        for arm in arms:
            sample=[r for r in rows if r['mode']==m and r['candidate']==arm]
            block=[r for r in sample if (float(r['speed']),int(r['gap']))==SCENARIO]
            table.append(dict(candidate=arm,all=summary(sample),primary=summary(block)))
        ranking=sorted(table,key=rank)
        board[m]={'chosen':ranking[0]['candidate'],'ranking':ranking}
    return dict(rows=len(rows),n=len(rows)*128,elapsed=float(rows[-1]['wall']),board=board)

def save(data,dst):
    with Path(dst).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(data,f,indent=1,allow_nan=False)
        f.write('\n')
    for family,r in data['board'].items():
        top=r['ranking'][0]
        print(family,r['chosen'],top['primary']['finish'],top['primary']['gates'],round(top['primary']['mean'],5),
              top['all']['finish'],top['all']['gates'],round(top['all']['mean'],5))
