"""Summarize the frozen held-out direction test at the layout and fit level."""
import json,csv
from pathlib import Path
import numpy as np
from bounded.lock import verify,sha
from bounded.metrics import Crossed,interval
from bounded.split import layouts
from .signals import HELD,SEEDS,DIR,PREFIX,PERIOD,args

def select_example(eligible):
    if not eligible:return None
    def key(x):
        return abs(x['plus_margin']-x['minus_margin']),x['course'],x['seed'],x['tick']
    ordered=sorted(eligible,key=key)
    return ordered[(len(ordered)-1)//2]

def grid(actual,predicted):
    edges=np.linspace(-.4,.4,33)
    h=np.histogram2d(actual,predicted,bins=[edges,edges])[0].astype(int)
    return dict(outside=len(actual)-int(h.sum()),n=len(actual),counts=h.tolist())

def report():
    verify('signals')
    counts={k:np.zeros((len(SEEDS),512)) for k in ('n','zero','axial','est','signN','right','ahead','fail','near','survive','surviveAxial','surviveCost','tie','tieAxial','tieCost')}
    columns={b:i for i,(b,_) in enumerate(layouts(HELD))}
    eligible=[]
    data=[]
    runs=[]
    for i,seed in enumerate(SEEDS):
        file=PREFIX/f'joint-{seed}.csv'
        info=json.loads(file.with_suffix('.json').read_text())
        assert sha(file)==info['digest'] and info['seed']==seed
        runs.append(info)
        visited=set()
        with file.open(newline='') as f:
            for r in csv.DictReader(f):
                d={k:(int(v) if k in ['seed','course','tick','gate'] else float(v)) for k,v in r.items()}
                assert all(np.isfinite(v) for v in d.values())
                j=columns[d['course']]
                tick=d['tick']
                assert d['seed']==seed and tick%PERIOD==(5*(j//128)+seed)%PERIOD
                assert (tick,j) not in visited
                visited.add((tick,j))
                y,a,p=d['cost'],d['axial'],d['estimate']
                assert abs(a+.38*.6*.75*d['delta_x'])<2.e-7
                sign=abs(y)>.03
                for name,v in [('n',1),('zero',y*y),('axial',(a-y)**2),('est',(p-y)**2),
                               ('signN',sign),('right',sign and y*p>0),('ahead',sign and y*a>0),
                               ('fail',abs(d['failure_difference'])),('near',d['near_difference']!=0)]:
                    counts[name][i,j]+=v
                # Test the specific pair decision where only one continuation
                # crashes. This is a conditional diagnostic, not an estimate
                # of what would happen on a whole flight with a new policy.
                difference=d['failure_difference']
                assert difference in (-1.,0.,1.)
                if difference:
                    for code,forecast in [('',p),('Axial',a),('Cost',y)]:
                        counts['survive'+code][i,j]+=int(difference*forecast>0.)
                        counts['tie'+code][i,j]+=int(forecast==0.)
                for k in ('plus','minus'):
                    if d[k+'_time']<=0:continue
                    r=d[k+'_radius']-.1-np.hypot(d[k+'_y'],d[k+'_z'])
                    assert abs(r-d[k+'_margin'])<1.e-6
                if d['plus_time']>0 and d['minus_time']>0:
                    assert d['plus_radius']==d['minus_radius']
                    if d['plus_margin']*d['minus_margin']<0 and abs(d['failure_difference'])==1:
                        assert np.sign(d['minus_margin']-d['plus_margin'])==d['failure_difference']
                        eligible.append(d)
                data.append((y,a,p))
        assert len(visited)==sum(r['pairs'] for r in info['logs'])
        assert (counts['n'][i]>0).all()
    y,a,p=np.asarray(data).T
    boot=Crossed(n=512)
    point={k:float(x.sum()) for k,x in counts.items()}
    means={k:boot.mean(x) for k,x in counts.items()}
    def compare(num,den,savings):
        def fn(x):return 1.-x if savings else x
        obs=fn(point[num]/point[den])
        draws=fn(means[num]/means[den])
        seeds=fn(counts[num].sum(1)/counts[den].sum(1))
        return dict(value=obs,ci=interval(draws),perSeed=seeds.tolist())
    result=dict(total=point,zero=compare('est','zero',True),forward=compare('est','axial',True),
       sign=compare('right','signN',False),signForward=compare('ahead','signN',False),
       rmse={k:float(np.sqrt(point[k]/point['n'])) for k in ('est','zero','axial')},
       eligible=len(eligible),example=select_example(eligible),linearGrid=grid(y,a),fittedGrid=grid(y,p),
       elapsed=sum(r['elapsed'] for r in runs),decisions=sum(x['decisions']+x['extra'] for r in runs for x in r['logs']))
    fail=counts['fail']
    subset=dict(pairs=int(point['fail']),courses=int((fail.sum(0)>0).sum()),
                flights=int((fail>0).sum()),perFit=fail.sum(1).astype(int).tolist())
    for label,k in [('learned',''),('axial','Axial'),('measured','Cost')]:
        wins=counts['survive'+k]
        ties=counts['tie'+k]
        wrong=fail-wins-ties
        assert (wrong>=0).all()
        subset[label]=dict(correct=int(wins.sum()),ties=int(ties.sum()),wrong=int(wrong.sum()),
                           perFit=wins.sum(1).astype(int).tolist())
    # Include the raw disagreement counts. Repeated queries on the same
    # layout may be highly correlated, so do not apply an IID binomial test.
    result['survival']=subset
    return result
if __name__=='__main__':
    info=report()
    print({k:v for k,v in info.items() if 'Grid' not in k})
    (DIR/'signals.json').write_text(json.dumps(info,indent=1,allow_nan=False)+'\n')
