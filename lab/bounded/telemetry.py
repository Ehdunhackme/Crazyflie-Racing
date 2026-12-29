"""Log commands and clearances for secondary diagnostics after termination.

Observer for a single batch. It has no callback into the pilot. Each
controller still receives the unchanged Fleet and exactly the same sensor
channels through forwarded methods. The probe re-runs without this logger.
"""
import numpy as np
from base64 import b64encode
from .split import PRIMARY

class Commands:
    def __init__(self,sim):
        self.sim=sim
        self.issued=[]
    def __getattr__(self,name):return getattr(self.sim,name)
    def advance(self,a,*args,**kw):
        self.issued.append(a.detach().numpy().copy())
        return self.sim.advance(a,*args,**kw)
    def summarize(self,*,with_times=False):
        m=self.sim.meta
        assert (m[:,1]>0).all()
        valid=np.ceil(m[:,3].astype('f8')*10.-1.e-4).astype(int)
        u=np.stack(self.issued,axis=1)
        assert u.shape==(len(m),valid.max(),3)
        live=np.arange(u.shape[1])[None,:]<valid[:,None]
        assert np.isfinite(u[live]).all() and np.abs(u[live]).max()<=1.000001
        from feedback import hits
        h=hits(self.sim)
        cleared=(h[:,:,0]>0)&(h[:,:,4]>=0.)
        assert np.array_equal(cleared.sum(1),m[:,2])
        small=cleared&(h[:,:,4]<.1)
        tight=cleared&(h[:,:,4]<.05)
        diff=(np.diff(u.astype(float),axis=1)[live[:,1:]]**2).sum()
        ok=m[:,1]==1
        times={}
        if with_times:
            # Record the first 5 ms sample containing each successful crossing.
            # Zero marks gates the pilot did not pass. Row order is lane order.
            ticks=np.where(cleared,np.ceil(h[:,:,0]*200.-1.e-8),0.).astype('<u2')
            assert np.array_equal(ticks>0,cleared) and (ticks<=4000).all()
            assert np.array_equal(ticks[ok,7],np.rint(m[ok,3]*200.))
            times['passTicks']=b64encode(ticks.tobytes()).decode('ascii')
        return dict(**times,gates=int(cleared.sum()),finish=int(ok.sum()),decisions=int(live.sum()),
            changed=float(diff),steps=int(live[:,1:].sum()),lat=int((np.abs(u[live,1])>=.99).sum()),
            axial=int((np.abs(u[live,0])>=.99).sum()),vertical=int((np.abs(u[live,2])>=.99).sum()),
            peak=float(m[ok,4].sum(dtype='f8')),ten=int(small.sum()),five=int(tight.sum()),
            closeFlight=int((small.any(axis=1)&ok).sum()),closeByGate=small.sum(0).tolist(),
            reachedByGate=cleared.sum(0).tolist())

def collect(sim,runner,b,v,gap):
    recorder=Commands(sim)
    m=runner(recorder,b,v,gap)
    stats=recorder.summarize(with_times=(v,gap)==PRIMARY)
    return m,dict(base=b,speed=v,gap=gap,**stats)

def aggregate(rows,record):
    fields='gates finish decisions changed steps lat axial vertical peak ten five closeFlight'.split()
    d={name:sum(r[name] for r in rows) for name in fields}
    assert d['decisions']==int(np.ceil(record.time*10.-1.e-4).sum())
    assert d['gates']==int(record.gates.sum()) and d['finish']==int(record.ok.sum())
    assert d['steps']==d['decisions']-record.time.size
    assert d['gates']>=d['ten']>=d['five']>=0 and 0<=d['closeFlight']<=d['finish']
    for label,expected in [('closeByGate',d['ten']),('reachedByGate',d['gates'])]:
        a=np.asarray([r[label] for r in rows])
        assert a.shape==(len(rows),8) and a.sum()==expected
        d[label]=a.sum(0).tolist()
    d.update(lateralPct=100.*d['lat']/d['decisions'],rmsStep=float(np.sqrt(d['changed']/d['steps'])),
             peakForward=d['peak']/d['finish'] if d['finish'] else None,
             tenPct=100.*d['ten']/d['gates'] if d['gates'] else None,
             closePct=100.*d['closeFlight']/d['finish'] if d['finish'] else None)
    return d
