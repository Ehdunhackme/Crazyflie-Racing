"""Crossed seed/course intervals for calibration of a 90% error radius."""
import numpy as np
import json
from pathlib import Path

def analyze():
    raw=np.loadtxt('coverage.csv',delimiter=',',skiprows=1)
    assert np.all(np.isfinite(raw)) and raw.shape[1]==11
    nseed=5
    out=[]
    for horizon in (16,20):
        for group in ('all','early','long'):
            part=raw[raw[:,5]==horizon]
            if group=='early':part=part[part[:,3]<=5]
            if group=='long':part=part[part[:,3]>=10]
            ix=np.lexsort((part[:,3],part[:,2],part[:,1],part[:,0]))
            r=part[ix].reshape(nseed,-1,11)
            assert (r[:,:,0]==np.arange(62,67)[:,None]).all()
            assert (r[:,:,1:6]==r[:1,:,1:6]).all()
            assert np.array_equal(r[:,:,8],np.broadcast_to(r[:1,:,8],r[:,:,8].shape))
            courses,index,counts=np.unique(r[0,:,1],return_inverse=True,return_counts=True)
            assert len(np.unique(r[0,:,1:4],axis=0))==r.shape[1]
            rng=np.random.default_rng(64421)
            ws=rng.multinomial(5,[.2]*5,5000)/5
            wc=rng.multinomial(len(courses),np.full(len(courses),1/len(courses)),5000)
            den=wc@counts
            def interval(x):
                totals=np.stack([np.bincount(index,weights=d) for d in x])
                z=np.einsum('rs,si,ri->r',ws,totals,wc,optimize=False)/den
                return np.quantile(z,[.025,.975]).tolist()
            def score(y,radius):
                err=y-radius
                return np.maximum(.9*err,-.1*err)
            for i,name in enumerate(('transverse','arrival')):
                y=r[:,:,6+i]
                a,b=r[:,:,8],r[:,:,9+i]
                def stats(radius):
                    ok=y<=radius
                    return dict(coverage=float(ok.mean()),mean_radius=float(radius.mean()),
                        pinball=float(score(y,radius).mean()),coverCI=interval(ok))
                diff=score(y,b)-score(y,a)
                out.append(dict(horizon=horizon*.1,group=group,target=name,n=int(r.shape[1]),
                     courses=len(courses),seeds=nseed,table=stats(a),model=stats(b),
                     change=float(diff.mean()),changeCI=interval(diff)))
    return out

if __name__=='__main__':
    x=analyze()
    Path('reliability.json').write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
    for r in x:
        print(r['horizon'],r['group'],r['target'],r['n'],round(r['table']['coverage'],3),
              round(r['model']['coverage'],3),round(r['change'],5),np.round(r['changeCI'],5))
