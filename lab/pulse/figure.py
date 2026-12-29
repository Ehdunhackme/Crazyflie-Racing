"""Small, replay-derived close-ups for Figure 1 in the local article.

Only display values are rounded. The full precision controller trace remains
in optics-demo.json. These graphics never write to the score directory.
"""
import csv,hashlib,json,math,sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def compact(x):
    if isinstance(x,list):return [compact(v) for v in x]
    if type(x) is float:return round(x,6)
    if isinstance(x,dict):return {k:compact(v) for k,v in x.items()}
    return x

def historical():
    d=read('branches/signals.json')
    total=d['total']
    ex=d['example']
    def one(which):
        return [ex[which+'_'+j] for j in ('time','y','z','radius','margin')]
    branch=read('pulse/example/case.json')
    k=branch['runs']['stay']['decision']['passed']
    def row(side):
        return branch['runs'][side]['crossings'][k]
    old,new=row('stay'),row('change')
    assert k==5 and old[4]<0<new[4] and branch['tick']==51 and abs(branch['value']-.34)<1.e-5
    for t,y,z,r,m in [one('plus'),one('minus'),old,new]:
        assert t>0 and abs(r-.1-math.hypot(y,z)-m)<1.e-6
    log=Path('branches/trained/imitate-joint-62/log.csv')
    with log.open(newline='') as stream:
        fits=list(csv.DictReader(stream))
    assert len(fits)==16 and [int(r['step']) for r in fits]==list(range(1,17))
    norms=[[float(r[k]) for k in ('path_norm','event_norm','beta','cosine')] for r in fits]
    assert all(v>0 and w>0 and beta>0 and -1<=corr<=1 for v,w,beta,corr in norms)
    assert int(total['n'])==23472 and int(total['fail'])==32
    actor=dict(gate=ex['gate'],a=one('minus'),b=one('plus'),n=int(total['n']),fail=int(total['fail']),
        count=d['eligible'],right=int(total['survive']),norms=norms,seed=62,step=ex['tick'],
        delta=[ex['delta_'+k] for k in ('x','y','z')],cost=ex['cost'],estimate=ex['estimate'])
    a,b=(branch['runs'][n]['end'] for n in ('stay','change'))
    decision=branch['runs']['stay']['decision']
    assert decision==branch['runs']['change']['decision']
    assert decision['decisionBoundary'] and decision['adviceAtThisState']==0
    assert decision['age'][0]>.2 and decision['inSamplePrediction'][1]>.005
    # The first branch has failed at the end of the rollout. Only the
    # second is still flying, so only it receives a terminal speed term.
    assert a[2]==1 and b[2]==0 and branch['runs']['change']['crossings'][-1][0]>.1*(branch['tick']+16)
    parts=[(b[3]-a[3])*.25, .03*(b[4]-4.), 2.*(a[2]-b[2]), a[1]-b[1]]
    assert abs(sum(parts)-(b[0]-a[0]))<1.e-7
    assert abs(sum(parts)-branch['sample'][0])<1.e-6
    pace=dict(gate=k+1,a=old,b=new,tick=branch['tick'],value=branch['value'],gain=branch['sample'][0],
        prediction=decision['inSamplePrediction'][1],predictions=decision['inSamplePrediction'],
        parts=parts,age=decision['age'][0])
    return actor,pace

def evaluate_frame(log,crossings,frame):
    """Postflight only. Evaluate centers at the expected time, never at
    a nearest gate sample or the (typically different) time of arrival."""
    p=frame['first']
    if p['eta'] is None:
        assert p['center'] is None
        return None
    t=frame['tick']*.1+p['eta']
    if t>log[-1][0]:return None
    g=p['number']-1
    k=17+4*g
    n=min(int(t*200),len(log)-2)
    a,b=log[n:n+2]
    w=(t-a[0])/(b[0]-a[0])
    assert 0<=g<8 and -.0001<=w<=1.0001
    center=[a[j]+w*(b[j]-a[j]) for j in range(k,k+3)]
    dx,dy,dz=[x-y for x,y in zip(p['center'],center,strict=True)]
    assert abs(a[k+3]-b[k+3])<1.e-7
    return dict(time=t,xyz=center,radius=b[k+3],plane=math.hypot(dy,dz),depth=abs(dx),
                lag=crossings[g][0]-t)

def postflight(clip,frames):
    # Replay positions use x, y, z, radius at indices 17+4*g : 21+4*g.
    # Confirm each index against the separately scored pass.
    log=clip['motion']
    assert all(len(row)==49 and abs(row[0]-i*.005)<1.e-6 for i,row in enumerate(log))
    assert len(clip['crossings'])==8
    for i,(t,y,z,r,margin) in enumerate(clip['crossings']):
        j=min(int(t*200),len(log)-2)
        a,b=log[j:j+2]
        k=17+4*i
        f=(t-a[0])/(b[0]-a[0])
        assert -.0001<=f<=1.0001 and abs(a[k+3]-r)<1.e-6
        for axis,expected in enumerate((0.,y,z)):
            l=1+axis
            v=k+axis
            d=(a[l]-a[v])*(1-f)+(b[l]-b[v])*f
            assert abs(d-expected)<.0003,(i,d,expected)
        assert abs(r-.1-math.hypot(y,z)-margin)<1.e-6
    return [evaluate_frame(log,clip['crossings'],f) for f in frames]

def make(fixture):
    source=Path('optics-development.json' if fixture else 'pulse/optics-demo.json')
    film=Path('pilot-scene.json' if fixture else 'pulse/demo/pulse.json')
    dest=Path('optic-test.json' if fixture else 'pulse/figure.json')
    tape=read(source)
    clip=read(film)
    if not fixture:
        assert tape['replay']==sha(film) and tape['test']==sha('pulse/test.json')
        assert read('pulse/demo/example.json')['primary']==clip['controller']=='pulse'
        assert read('pulse/demo/example.json')['course']==tape['course']
    start=tape['start']
    stop=start+tape['span']
    assert stop-start==16 and tape['clock']==.1 and tape['radius']==.75
    actor,pace=historical()
    frames=tape['frames']
    assert len(clip['commands'])==len(frames)
    for j,f in enumerate(frames):
        assert f['tick']==j and f['camera']==clip['images'][j]
        assert sum(v//10 for v in f['camera'])==112*84
        assert len(f['forecast'])==18 and f['pose']==f['forecast'][0]
        assert max(abs(a-b) for a,b in zip(f['applied'],clip['commands'][j]))<1.e-6
        if start<=j<stop:assert f['camera']==[94080]
    # Start with the latest usable image before the blackout. Also mark its
    # midpoint, leaving the user free to inspect every other decision.
    initial=max(t for t in range(start) if len(frames[t]['camera'])>1 and frames[t]['first']['center'] is not None)
    data=compact(dict(fixture=fixture,flight=sha(film),source=sha(source),course=tape['course'],
        seed=tape['seed'],start=start,stop=stop,initial=initial,mid=(start+stop)//2,
        frames=frames,outcome=postflight(clip,frames),actor=actor,pace=pace))
    raw=json.dumps(data,separators=(',',':'),allow_nan=False)+'\n'
    if dest.exists():assert dest.read_text(encoding='utf8')==raw
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:f.write(raw)
    print(dest,initial,len(frames),len(raw),sha(dest)[:14])

if __name__=='__main__':
    assert sys.argv[1:] in ([],['--fixture'])
    make(bool(sys.argv[1:]))
