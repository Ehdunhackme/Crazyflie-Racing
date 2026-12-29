"""Paired, blocked value differences. This file does no simulator inference."""
import csv,json
import numpy as np
from .decisions import DEST,DIR,HEADER,TIMES,EVIDENCE,SEEDS,FAMILIES,verify,h

R=5000
BOOT=601118

def counts(terms,valid):
    # One index per layout reused by all the actors and fits. Preserve the
    # 128 layouts assigned to each of the eight intervention times.
    rng=np.random.default_rng(BOOT)
    assert terms.shape[:2]==valid.shape==(5,1024)
    z=np.concatenate((valid[...,None],np.where(valid[...,None],terms,0.)),axis=2).astype(float)
    base=z.sum((0,1))
    estimate=base[1:]/base[0]
    runs=[]
    for _ in range(R//100):
        s=rng.multinomial(5,np.full(5,.2),size=100)
        b=rng.multinomial(128,np.full(128,1./128),size=(100,8)).reshape(100,-1)
        value=np.einsum('ix,iy,xyz->iz',s,b,z,optimize=True)
        assert (value[:,0]>0).all()
        runs.append(value[:,1:]/value[:,:1])
    return estimate,np.percentile(np.concatenate(runs),[2.5,97.5],axis=0).T

def parse(actor,test):
    values=[]
    total=0.
    steps=0
    constants=[]
    for seed in SEEDS:
        stem=DEST/f'{actor}-{seed}'
        raw=stem.with_suffix('.csv')
        doc=json.loads(stem.with_suffix('.json').read_text())
        assert doc['start']==test['utc'] and doc['digest']==h(raw)
        total+=doc['seconds']
        steps+=doc['steps']
        rec=json.loads((DIR/'trained'/stem.name/'record.json').read_text())
        constants.append(rec['meanBySignMs'])
        target=[(b+7211*i,t) for b,t in zip(EVIDENCE,TIMES,strict=True) for i in range(128)]
        rows=[]
        with raw.open(newline='') as f:
            reader=csv.reader(f)
            assert next(reader)==HEADER
            for record,(layout,time) in zip(reader,target,strict=True):
                a,s,b,t,on,passed,used,*measured=record
                assert a==actor and (int(s),int(b),int(t))==(seed,layout,time)
                assert int(used)==int(bool(int(on)) and int(passed)<6)
                if not int(used):assert not any(measured)
                rows.append([float(used)]+[float(k or '0') for k in measured])
        values.append(rows)
    return np.asarray(values),np.array(constants),total,steps

def assess(actor,test):
    data,constants,elapsed,steps=parse(actor,test)
    assert data.shape==(5,1024,15) and np.isfinite(data).all()
    valid,visible,chosen,qm,qp,minus,plus,m1,m2,d0,dm,dp,first,second,age=data.transpose(2,0,1)
    valid=valid.astype(bool)
    visible=visible.astype(bool)
    assert not np.any((chosen>0.)&~visible) and np.isin(chosen,[-1.,0.,1.]).all()
    # Recompute the choice in float32 as in the controller, including ties.
    q=np.stack((qm,np.where(visible,qp,-np.inf)),2).astype(np.float32)
    replay=np.where(q.max(2)>.005,2*q.argmax(2)-1,0)
    assert np.array_equal(replay,chosen)
    realized=1000.*np.stack((minus,plus),2)
    pred=1000.*np.stack((qm,qp),2)
    control=1000.*np.where(visible,plus,0.)
    value=1000.*np.where(chosen<0,minus,chosen*plus)
    upper=np.maximum.reduce([1000.*minus,np.zeros_like(value),control])
    mean,ci=counts(np.stack([value,control,value-control,upper,upper-value,upper-control],2),valid)
    rows={k:dict(estimate=x,ci=y.tolist()) for k,x,y in zip(
        ('head','fixed','gain','best','headGap','fixedGap'),mean,ci,strict=True)}
    assert abs(rows['headGap']['estimate']+rows['head']['estimate']-rows['best']['estimate'])<1.e-9
    def error(y):
        e=np.broadcast_to(y,realized.shape)[valid]
        r=realized[valid]
        keep=np.abs(r)>5.
        return dict(mae=float(np.abs(e-r).mean()),correct=int(np.sum((e*r>0.)&keep)),trials=int(keep.sum()))
    return dict(actor=actor,n=int(valid.sum()),total=int(valid.size),allowed=int(visible[valid].sum()),
       positive=int((chosen[valid]>0.).sum()),negative=int((chosen[valid]<0.).sum()),
       value=rows,predicted=error(pred),constant=error(constants[:,None,:]),
       seconds=elapsed,steps=steps,
       bySeed=[float(np.mean((x-y)[keep])) for x,y,keep in zip(value,control,valid,strict=True)])

def main():
    test=verify('test')
    out=dict(draws=R,seed=BOOT,frames=TIMES)
    for actor in FAMILIES:
        obs=assess(actor,test)
        print(actor,obs['n'],obs['value']['gain'],obs['predicted'])
        out[actor]=obs
    p=DIR/'decisions.json'
    if not p.exists():
        with p.open('x') as f:json.dump(out,f,indent=1,allow_nan=False)
    else:assert json.loads(p.read_text())=={**out,'frames':list(TIMES)}

if __name__=='__main__':main()
