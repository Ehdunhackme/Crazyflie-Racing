"""Hold one policy fixed, change the length of the camera outage.

The 12% random drops stay active in all conditions. Time comparisons use
only common successes. Timestamps locate an event relative to the scheduled
outage. They do not establish when a particular ring becomes visible again.
"""
import numpy as np

def failures(panel,start,gap):
    code=panel.code
    miss=code==3
    dnf=~panel.ok
    tick=np.rint(200*panel.time).astype('i4')
    begins=np.asarray(start)[None,:]*20
    if gap:
        where=dict(before=int((dnf&(tick<=begins)).sum()),
            during=int((dnf&(tick>begins)&(tick<=begins+20*gap)).sum()),
            after=int((dnf&(tick>begins+20*gap)).sum()))
    else:where=dict(noForcedGap=int(dnf.sum()))
    assert sum(where.values())==int(dnf.sum())
    return dict(lost=int(dnf.sum()),layouts=int(dnf.any(axis=0).sum()),when=where,
        byGate={str(j):int((miss&(panel.gates==j-1)).sum()) for j in range(1,9)},
        state=int((code==2).sum()),timeout=int((code==4).sum()))

def differences(a,b,boot):
    # Left minus right, longer minus shorter outage. Keep the fixed draw order.
    r=boot.comparison(a,b)
    assert r['won']+r['both']==int(a.ok.sum())
    assert r['lost']+r['both']==int(b.ok.sum())
    return {k:r[k] for k in ('won','lost','both','delta','timeCI','finish','finishCI','gates','gateCI','faster','ties')}

def report(bench,primary,order,boot):
    _,start=zip(*order,strict=True)
    cells=bench[primary]
    info=[]
    paired=[]
    for (v,t),panel in cells.items():
        f=failures(panel,start,t)
        assert sum(f['byGate'].values())+f['state']+f['timeout']==f['lost']
        info.append(dict(peak=v,gap=t/10,**f))
    for long,short in ((10,0),(16,0),(20,0),(20,16)):
        a,b=cells[2.,long],cells[2.,short]
        paired.append(dict(long=long/10,short=short/10,**differences(a,b,boot)))
    return dict(policy=primary,conditions=info,comparisons=paired)
