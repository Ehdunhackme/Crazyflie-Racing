"""Independent stdlib recount of isolated action changes, before bootstrapping."""
import csv,hashlib,json,math,struct
from pathlib import Path
from statistics import fmean
from collections import Counter

ROOT=Path(__file__).resolve().parent
CLOCK=[3,9,15,21,27,33,39,45]
TRIALS=[(614076327+k*2000000+lane*7211,tick)
        for k,tick in enumerate(CLOCK) for lane in range(128)]

def obj(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))

def f32(t):
    return struct.unpack('f',struct.pack('f',t))[0]

def same(a,b):
    if a is None or b is None:assert a==b
    else:assert math.isclose(a,b,rel_tol=1.e-10,abs_tol=1.e-9),(a,b)

def lane(actor,seed,when):
    marker=obj(f'decisions/{actor}-{seed}.json')
    assert marker['start']==when
    path=ROOT/f'decisions/{actor}-{seed}.csv'
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==marker['digest']
    meta=obj(f'trained/{actor}-{seed}/record.json')
    assert (meta['actor'],meta['seed'])==(actor,seed)
    avg=meta['meanBySignMs']
    pairs=[]
    with path.open(newline='',encoding='utf8') as f:
        for row,pair in zip(csv.DictReader(f),TRIALS,strict=True):
            assert row['actor']==actor and int(row['seed'])==seed
            assert pair==(int(row['course']),int(row['tick']))
            use=bool(int(row['active'])) and int(row['passed'])<6
            assert use==bool(int(row['used']))
            if not use:
                assert not any(list(row.values())[7:])
                continue
            col={k:float(v) for k,v in row.items() if k!='actor'}
            assert all(map(math.isfinite,col.values()))
            known=bool(int(col['first']) and int(col['second']))
            ok=known and col['age']<=f32(.20001)
            assert int(ok)==col['allow']
            q={-1:col['qminus'],1:col['qplus']}
            ret={-1:1000*col['less'],0:0.,1:1000*col['more']}
            fail={-1:col['failedLess'],0:col['failed'],1:col['failedMore']}
            def action(can):
                k=-1 if not can or q[-1]>=q[1] else 1
                return k if q[k]>f32(.005) else 0
            chosen,noveto=action(ok),action(known)
            assert chosen==int(col['choice'])
            mode=Counter(n=1,allowed=int(ok),stale=int(known and not ok),
                positive=int(chosen==1),negative=int(chosen==-1),different=int(noveto!=chosen))
            assert noveto==chosen or (noveto==1 and not ok and known)
            effect=ret[noveto]-ret[chosen]
            failures=fail[chosen]-fail[noveto]
            mode.update(saved=int(failures==1),lost=int(failures==-1),better=int(effect>5),worse=int(effect< -5))
            best=max(ret[-1],ret[0],ret[int(ok)])
            totals=dict(fixed=ret[int(ok)],head=ret[chosen],best=best,gain=ret[chosen]-ret[int(ok)],
                        headGap=best-ret[chosen],fixedGap=best-ret[int(ok)],veto=effect)
            for ai,k in enumerate((-1,1)):
                observed=ret[k]
                if abs(observed)>5:mode['threshold']+=1
                for key,predicted in [('constant',avg[ai]),('predicted',1000*q[k])]:
                    totals[key]=totals.get(key,0.)+.5*abs(predicted-observed)
                    if abs(observed)>5 and predicted*observed>0:mode[key]+=1
            pairs.append((mode,totals))
    return pairs

def age_check(pairs,ref):
    tally=sum((r[0] for r in pairs),Counter())
    for key in ['n','stale','different','better','worse','saved','lost']:
        assert ref[key]==tally[key],(key,tally[key],ref[key])
    same(ref['mean'],fmean(r[1]['veto'] for r in pairs))
    affected=[r[1]['veto'] for r in pairs if r[0]['different']]
    same(ref['affectedMean'],fmean(affected) if affected else None)
    return tally

def main():
    control=obj('test.json')
    values=obj('decisions.json')
    age=obj('visibility.json')
    assert values['draws']==age['draws']==5000 and values['frames']==age['ticks']==CLOCK
    seeds=age['seeds']
    assert seeds==control['seeds']==list(range(62,67))
    with (ROOT/'layouts.csv').open(newline='') as f:
        held={int(r['course']) for r in csv.DictReader(f)}
    assert len(held)==2048 and not held.intersection(x[0] for x in TRIALS)
    assert len(TRIALS)==len({x[0] for x in TRIALS})==1024
    for actor in ('joint','motion','policy'):
        y,z=values[actor],age[actor]
        rows=[]
        for i,seed in enumerate(seeds):
            outcomes=lane(actor,seed,control['utc'])
            same(y['bySeed'][i],fmean(r[1]['gain'] for r in outcomes))
            age_check(outcomes,z['bySeed'][i])
            rows.extend(outcomes)
        assert y['total']==len(seeds)*len(TRIALS)
        totals=age_check(rows,z)
        for key in ['n','allowed','positive','negative']:assert totals[key]==y[key]
        for key,entry in y['value'].items():
            same(entry['estimate'],fmean(r[1][key] for r in rows))
        for key in ('predicted','constant'):
            assert totals['threshold']==y[key]['trials']
            assert totals[key]==y[key]['correct']
            same(y[key]['mae'],fmean(r[1][key] for r in rows))
        print(actor,'verified',len(rows),'eligible decisions and both requested speeds')

if __name__=='__main__':main()
