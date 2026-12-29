"""Plot inputs with explicit conditioning, sample counts and units."""
from report import read,write,SEEDS,LAYOUTS
from pathlib import Path
from collections import defaultdict
import numpy as np, json
from math import hypot


def forecasts():
    keys='seed,course,speed,gate,horizon,reference,width,scaled,cv,harmonic,depth_reference,depth_width,depth_scaled,depth_cv,depth_harmonic'
    with open('horizon.csv') as f:
        assert f.readline().strip()==keys
        logs=np.loadtxt(f,delimiter=',')
    assert logs.shape[1]==15 and np.isfinite(logs).all()
    total={}
    names=('reference','width','scaled','cv','harmonic')
    for v in [0.,1.,1.5,2.]:
        stats=[]
        for j in range(21):
            rows=logs[(logs[:,2]==v)&(logs[:,4]==j/10)]
            rows=rows[np.lexsort((rows[:,3],rows[:,1],rows[:,0]))]
            id_pairs=[(int(r[1]),int(r[3])) for r in rows]
            n=len(rows)//len(SEEDS)
            assert np.array_equal(rows[:,0],np.repeat(SEEDS,n))
            assert id_pairs==id_pairs[:n]*len(SEEDS) and len(set(id_pairs))==n
            def errors(start):
                return np.ascontiguousarray(rows[:,start:start+len(names)].T).reshape(len(names),len(SEEDS),n)
            err=errors(5)
            depth=errors(10)
            assert np.isfinite(err).all() and np.all(depth<=err+.00001)
            assert np.all(err[[0,3,4]]==err[[0,3,4],:1])
            group=np.unique([k[0] for k in id_pairs[:n]],return_inverse=True)[1]
            counts=np.bincount(group)
            stats.append(dict(t=j/10,n=n,forecasts=n*len(SEEDS),courses=len(counts),
                mean=err.mean((1,2)).tolist(),p90=np.quantile(err,.90,axis=(1,2)).tolist(),
                depth=depth.mean((1,2)).tolist(),perSeed=err.mean(2).tolist()))
            if j in (16,20):
                # One course draw supplies all of that flight's targets.
                # Cross that draw with a common independent seed draw.
                rng=np.random.default_rng(512002)
                wc=rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),5000)
                ws=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),5000)/len(SEEDS)
                den=wc@counts
                for r,ref in ((0,'old'),(1,'matched'),(4,'bank')):
                    diff=np.stack([np.bincount(group,weights=col) for col in err[2]-err[r]])
                    delta=np.einsum('rs,si,ri->r',ws,diff,wc,optimize=False)/den
                    stats[-1][ref+'CI']=np.quantile(delta,[.025,.975]).tolist()
            if v==2. and j==16:
                # Focus the density panel on the two learned observers.
                # Preserve the unplotted right tail as counts in the caption.
                step=.02
                edges=np.arange(31)*step
                hist=np.stack([np.histogram(x,edges)[0] for x in err])
                overflow=err[0].size-hist.sum(axis=1)
                density=dict(step=step,hist=(hist/(err[0].size*step)).round(7).tolist(),
                             overflow=overflow.tolist(),n=int(err[0].size))
        total[str(v)]=stats
    return total,density

def range_histogram():
    # Match the density panel to the actual retraining intervention.
    d=json.loads(Path('range.json').read_text())
    a=np.loadtxt('range-test.csv',delimiter=',',skiprows=1)[:,3:5]
    assert a.shape==(d['n']*len(SEEDS),2)
    assert np.allclose(a.mean(0),d['means'][:2])
    step=.02
    edges=np.arange(31)*step
    hist=np.stack([np.histogram(x,edges)[0] for x in a.T])
    return dict(**d,step=step,hist=(hist/(len(a)*step)).round(7).tolist(),
                overflow=(len(a)-hist.sum(1)).tolist(),trials=len(a))

def matched_crossings():
    first={}
    for name in ('refined','staticpos'):
        items={}
        for seed in SEEDS:
            rows=read(f'scores/crossings-{name}-{seed}.csv')
            for r in rows:
                assert int(r['seed'])==seed
                age=float(r['time'])-float(r['start_s'])
                if not (0<=age<1.6):continue
                key=(seed,int(r['course']))
                if key in items:continue
                rad=float(r['radius'])-.10
                dy,dz=[float(r[axis]) for axis in ('dy','dz')]
                assert abs(rad-hypot(dy,dz)-float(r['margin']))<1e-6
                items[key]=[int(r['gate']),dy/rad,dz/rad,float(r['margin'])]
        first[name]=items
    common=sorted(set.intersection(*(set(q) for q in first.values())))
    assert all(first['refined'][key][0]==first['staticpos'][key][0] for key in common)
    out=dict(n=len(common),limit=1.6,bins=31)
    for name,items in first.items():
        xy=np.array([items[k] for k in common])
        h=np.histogram2d(xy[:,1],xy[:,2],bins=out['bins'],range=2*[[-out['limit'],out['limit']]])[0]
        out['flight' if name=='refined' else 'hold']=dict(count=len(items),passed=int((xy[:,3]>=0).sum()),outside=int(len(common)-h.sum()),
                       hist=h.astype(int).T[::-1].tolist(),radius=float(np.median(np.linalg.norm(xy[:,1:3],axis=1))))
    return out

def audit_cases():
    clips=json.loads(Path('cases.json').read_text())
    assert len(clips)==5
    movie,miss=clips[0],clips[-1]
    assert [x['speed'] for x in clips]==[2.,1.5,1.,0.,2.]
    assert len(set((x['seed'],x['policy'],x['start']) for x in clips[:4]))==1
    for c in clips:
        assert (c['seed'],c['start']) in LAYOUTS
        assert (c['span']==16 or (c is miss and c['span']==20)) and len(c['motion'])==1+round(c['rows'][-1][0]*200)
        for im in c['images']:assert sum(q//10 for q in im)==112*84
        for image in c['images'][c['start']:c['start']+c['span']]:assert image==[112*84*10]
    def summary(c):
        a=c['start']/10
        return dict(controller=c['controller'],speed=c['speed'],course=c['seed'],policy=c['policy'],start=a,gap=c['span']/10,
            hits=[i+1 for i,r in enumerate(c['crossings']) if a<=r[0]<a+c['span']/10 and r[4]>=0],
            passed=int(c['rows'][-1][15]),seconds=c['rows'][-1][0],
            final=min(r[4] for r in c['crossings'] if r[0]>0))
    assert movie['rows'][-1][16]==1 and miss['rows'][-1][16]==3
    return summary(movie),summary(miss)

def failure(rows):
    failed=[r for r in rows if int(r['result'])==3]
    offset=np.array([float(r['time'])-int(r['start'])/10 for r in failed])
    per=np.histogram(offset,[-100.,0.,1.6,2.6,100.])[0]
    median=float(np.median([-float(r['miss_margin']) for r in failed])) if failed else None
    return dict(count=len(failed),before=int(per[0]),during=int(per[1]),recovery=int(per[2]),
          late=int(per[3]),shortfall=median,gate=[sum(int(r['gates'])==i for r in failed) for i in range(8)])

def gallery():
    pred,hist=forecasts()
    movie,miss=audit_cases()
    plots=json.loads(Path('panels.json').read_text())
    for panel in plots:
        for name in ['pred','truth','bank']:
            assert np.array(panel[name]).shape==(2,21,3)
        distance=np.linalg.norm(np.array(panel['pred'])-panel['truth'],axis=2)
        assert abs(np.mean(distance**2)**.5-panel['rmse'])<.0001
    from wait_cases import check
    wait=check(json.loads(Path("waiting.json").read_text()))
    return dict(plots=plots,clip=movie,miss=miss,wait=wait,pred=pred,density=range_histogram(),crossings=matched_crossings())

if __name__=='__main__':
    x=gallery()
    write('examples.json',x)
    for j in [0,5,10,16,20]:print(x['pred']['2.0'][j])
    print(x['clip'],x['miss'])
    print(x['crossings']['n'],[(k,v['passed'],v['outside']) for k,v in x['crossings'].items() if isinstance(v,dict)])
