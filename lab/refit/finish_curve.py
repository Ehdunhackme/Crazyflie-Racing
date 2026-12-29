"""Count starts that finish by each deadline. No censoring of crashes."""
import csv,json
from .influence import FIELD
from .locks import DIR,h
from .layouts import SEEDS,PRIMARY
from .logs import RACES,ORDER
from bounded.deadlines import TIMES

# Evaluate every 1/20 s for plotting and count all timestamps through 20 s.
TICKS=tuple(range(0,4001,10))

def steps(histogram):
    running=0
    values=[]
    for t,n in enumerate(histogram):
        running+=n
        if t%10==0:values.append(running)
    assert len(values)==len(TICKS)
    return values

def series(name,panel,scores):
    table=panel['scores'][name]
    byseed=[]
    previous=scores['deadlines']['finishedBy'][name]
    for seed in SEEDS:
        filename=RACES/f'{name}-{seed}.csv'
        totals=[0]*4001
        assert h(filename)==json.loads(filename.with_suffix('.json').read_text())['digest']
        with filename.open(newline='') as f:
            observed=[]
            for row in csv.DictReader(f):
                if (float(row['speed']),int(row['gap']))!=PRIMARY:continue
                assert int(row['seed'])==seed and row['mode']==name
                observed.append((int(row['course']),int(row['start'])))
                if int(row['result'])==1:
                    tick=float(row['time'])*200
                    assert abs(tick-round(tick))<1.e-6 and 0<tick<=4000
                    totals[round(tick)]+=1
        assert observed==list(ORDER)
        byseed.append(steps(totals))
    assert [q[-1] for q in byseed]==table['perSeed']
    done=[sum(x) for x in zip(*byseed,strict=True)]
    assert done[-1]==table['finished'] and len(SEEDS)*len(ORDER)==table['n']
    assert [done[round(20*t)] for t in TIMES]==previous
    for q,k in ((.50,'t50'),(.90,'t90'),(.95,'t95')):
        reached=next((t/200 for t,count in zip(TICKS,done,strict=True) if count>=q*table['n']),None)
        if reached is None:assert table[k] is None
        else:assert table[k]-1.e-7<=reached<table[k]+.05-1.e-7
    return dict(id=name,n=table['n'],by=done)

def extract(scores):
    panel=scores['panels'][0]
    assert (panel['speed'],round(10*panel['gap']))==PRIMARY
    return dict(tickSeconds=.05,lines=[series(k,panel,scores) for k in FIELD])

if __name__=='__main__':
    assert steps([0,0,2,1]+[0]*6+[7,5]+[0]*3989)[:4]==[0,10,15,15]
    assert steps([0]*4000+[2])[-1]==2
    print('Checked inclusive 50 ms intervals and the 20 s cutoff.')
