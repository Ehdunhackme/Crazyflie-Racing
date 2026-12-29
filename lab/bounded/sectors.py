"""Where does a common finisher gain time? Predefined consecutive gate pairs."""
from base64 import b64decode
import numpy as np
from .metrics import interval

def ticks(blocks,panel):
    data=b''.join(b64decode(d['passTicks'],validate=True) for d in blocks)
    clocks=np.frombuffer(data,dtype='<u2').astype(np.int32).reshape(*panel.time.shape,8)
    seen=clocks>0
    assert np.array_equal(seen.sum(2),panel.gates)
    assert np.array_equal(seen,np.arange(8)<panel.gates[:,:,None])
    assert (np.diff(clocks,axis=2)[seen[:,:,1:]]>0).all()
    terminal=np.rint(panel.time*200.).astype(int)
    assert (clocks<=terminal[:,:,None]).all()
    assert np.array_equal(terminal[panel.ok],clocks[panel.ok,7])
    return clocks

def split(allpolicies,base,boot):
    a=allpolicies[base]
    out={}
    for name,b in allpolicies.items():
        if name==base:continue
        ok=a.ok&b.ok
        n=int(ok.sum())
        denom=boot.mean(ok)
        keep=denom>0
        elapsed=0.
        prior=0.
        parts=[]
        for gate in (2,4,6,8):
            current=(a.clock[:,:,gate-1]-b.clock[:,:,gate-1])*.005
            sector=current-prior
            allseeds=[float(np.mean(s[k])) if k.any() else None for s,k in zip(sector,ok)]
            mean=float(np.mean(sector[ok])) if n else None
            ci=interval(boot.mean(sector*ok)[keep]/denom[keep]) if keep.any() else None
            elapsed+=mean or 0.
            parts.append(dict(through=gate,seconds=mean,ci=ci,fit=allseeds))
            prior=current
        if n:
            assert abs(elapsed-np.mean((a.time-b.time)[ok]))<1.e-9
        out[name]=dict(both=n,usable=int(keep.sum()),parts=parts)
    return out
