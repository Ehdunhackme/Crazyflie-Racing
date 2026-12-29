"""Verify the age-only contrast with explicit examples and independent scalar choices."""
import numpy as np
from .visibility import contrast,summarize

def select(first,second,age,qm,qp,threshold=True):
    v=0 if qm<=np.float32(.005) else -1
    if first and second and (not threshold or age<=np.float32(.20001)):
        if qp>max(qm,np.float32(.005)):v=1
    return v

def test():
    rng=np.random.default_rng(129834)
    y=np.zeros((5,1024,15))
    ref=np.zeros((5,1024,5))
    values=np.array([-.2,0.,.003,.005,.006,.03,.18],dtype=np.float32)
    for i,j in np.ndindex(y.shape[:2]):
        if j%18==0:continue
        qm,qp=rng.choice(values,size=2)
        f,g,a=rng.integers(2,size=3)
        age=np.float32(rng.choice([.1,.2,.20001,.21,1.1]))
        l=select(f,g,age,qm,qp)
        r=select(f,g,age,qm,qp,False)
        allow=bool(f and g and age<=np.float32(.20001))
        v=rng.standard_normal(2)*.025
        d=rng.integers(2,size=3)
        row=[1,int(allow),l,qm,qp,*v,0.,0.,*d,f,g,age]
        y[i,j]=row
        scores={-1:v[0],0:0.,1:v[1]}
        failed={-1:d[1],0:d[0],1:d[2]}
        ref[i,j]=[1,int(f and g and not allow),int(l!=r),1000*(scores[r]-scores[l]),failed[l]-failed[r]]
    got=np.stack(contrast(y),axis=-1)
    assert np.array_equal(got,ref)
    t=summarize(y)
    assert t['saved']>0 and t['lost']>0
    assert t['better']+t['worse']<=t['different']<=t['stale']<=t['n']
    y[:,:,:]=0.
    y[:,:,0]=1
    assert summarize(y)['affectedMean'] is None
    y[2,7,1]=1
    try:contrast(y)
    except AssertionError:pass
    else:raise RuntimeError('accepted an increase with neither gate seen')
    print('verified',t['n'],'scalar decisions, including',t['different'],'changed choices')

if __name__=='__main__':test()
