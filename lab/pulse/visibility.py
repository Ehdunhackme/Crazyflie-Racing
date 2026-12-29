"""Effect of removing the age veto at the pre-specified single decisions."""
import csv,json
import numpy as np
from .value import parse,counts,R,BOOT
from .decisions import DIR,FAMILIES,verify,SEEDS,TIMES

def contrast(data):
    assert data.ndim==3 and data.shape[2]==15 and np.isfinite(data).all()
    use,allow,chosen,qm,qp,minus,plus,_,_,dead,dm,dp,first,second,age=data.transpose(2,0,1)
    for field in (use,allow,dead,dm,dp,first,second):
        assert np.isin(field,[0.,1.]).all()
    use=use.astype(bool)
    known=first.astype(bool)&second.astype(bool)
    current=age.astype(np.float32)<=np.float32(.20001)
    assert np.array_equal(known&current,allow.astype(bool))
    # Use the same tie handling as torch.max and the same float32 comparison.
    def policy(valid):
        values=np.stack((qm,np.where(valid,qp,-np.inf)),axis=-1).astype(np.float32)
        return np.where(use&(np.max(values,axis=-1)>np.float32(.005)),2*np.argmax(values,axis=-1)-1,0)
    def pick(code,left,center,right):
        return np.where(code<0,left,np.where(code>0,right,center))
    assert np.array_equal(policy(known&current),chosen)
    changed=policy(known)
    take=use&(changed!=chosen)
    stale=use&known&~current
    assert not (take&(~stale|(changed!=1))).any()
    gain=1000.*(pick(changed,minus,0.,plus)-pick(chosen,minus,0.,plus))
    saved=pick(chosen,dm,dead,dp)-pick(changed,dm,dead,dp)
    assert (gain[~take]==0.).all() and (saved[~take]==0.).all()
    return use,stale,take,gain,saved

def summarize(array):
    use,stale,take,gain,saved=contrast(array)
    assert use.shape==(5,1024)
    value,ci=counts(gain[...,None],use)
    def summary(valid,mask,affect,z,w):
        return dict(n=int(valid.sum()),stale=int(mask.sum()),different=int(affect.sum()),
            mean=float(z[valid].mean()) if valid.any() else None,
            affectedMean=float(z[affect].mean()) if affect.any() else None,
            better=int((z>5.).sum()),worse=int((z< -5.).sum()),
            saved=int((w>0.).sum()),lost=int((w<0.).sum()))
    total=summary(use,stale,take,gain,saved)
    assert abs(total['mean']-value[0])<1.e-8
    total.update(ci=ci[0].tolist(),bySeed=[summary(*x) for x in zip(use,stale,take,gain,saved,strict=True)])
    return total

def main():
    record=verify('test')
    other=json.loads((DIR/'decisions.json').read_text())
    doc=dict(draws=R,boot=BOOT,seeds=SEEDS,ticks=TIMES)
    rows=[]
    for actor in FAMILIES:
        y,_,_,_=parse(actor,record)
        result=doc[actor]=summarize(y)
        assert result['n']==other[actor]['n'] and result['stale']+other[actor]['allowed']<=result['n']
        print(actor,result['different'],'of',result['stale'],result['mean'],result['ci'],result['saved'],result['lost'])
        for s,r in zip(SEEDS,result['bySeed'],strict=True):
            rows.append(dict(actor=actor,seed=s,**r))
    out=json.dumps(doc,indent=1,allow_nan=False)+'\n'
    path=DIR/'visibility.json'
    if path.exists():assert path.read_text()==out
    else:
        with path.open('x') as f:f.write(out)
    tab=DIR/'visibility.csv'
    if tab.exists():
        with tab.open(newline='') as f:
            assert list(csv.DictReader(f))==[{k:'' if v is None else str(v) for k,v in r.items()} for r in rows]
    else:
        with tab.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

if __name__=='__main__':main()
