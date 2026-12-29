"""Fresh courses with a larger excursion. Never retune a raced model on this panel."""
from variants import ADDITIONAL
from pathlib import Path
import numpy as np
import os,sys,csv,ctypes as C,json,argparse
from course import SEEDS,HEADER,starts,emit
from arc_build import LIB

BASES=(1660000000,1662000000,1664000000,1666000000)
LAYOUTS=[(b+i*7211,int(t)) for b in BASES for i,t in enumerate(starts(b))]
GROUP=('refined','noanchor','learned','fittedhead','firstplan','awareppo','awaremotion',*ADDITIONAL)
SCALES=(1.,1.6)
ROOT=Path('excursions')
def simulator():
    from fleet import Fleet
    os.environ['RACE_DLL']=str(LIB)
    sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    return sim

def reset(sim,base,scale):
    sim.lib.set_excursion(C.c_double(scale))
    sim.sensor(1,.12)
    sim.window(starts(base),np.full(128,16))
    sim.reset(base,1.)

def geometry(sim):
    """Post-hoc labels. y(t) = b + a sin(wt + phase), a*w = 2."""
    x,y=sim.dump(True)
    y=y.numpy().astype(np.float64)
    def position(t):
        p=np.empty((128,8,3),np.float32)
        sim.lib.future_labels(C.c_double(t),C.c_void_p(p.ctypes.data))
        return p.astype(np.float64)
    p=np.stack([position(k*.3) for k in range(4)])
    delta=np.diff(p[:,:,:,1:],axis=0)
    z=np.sum((delta[2]+delta[0])*delta[1],axis=2)/(2*(delta[1]**2).sum(axis=2))
    w=np.arccos(z)/.3
    c=(p[0,:,:,1:]+y[:,:,3:5]*(np.sin(.3*w)/w)[:,:,None]-p[1,:,:,1:])/(1-z)[:,:,None]
    center=p[0,:,:,1:]-c
    a=np.sqrt(c**2+(y[:,:,3:5]/w[:,:,None])**2)
    assert np.max(np.abs(a[:,:,0]*w-2.))<.001
    assert np.max(a[:,:,1]-a[:,:,0])<.022
    assert np.max(np.abs(p[0]-y[:,:,:3]))<1.e-6
    return x.numpy()[:,:17],np.stack([y[:,:,0],*np.moveaxis(center,-1,0),y[:,:,5]-.1,*np.moveaxis(a,-1,0),w],axis=2)

def self_test():
    from fleet import Fleet,torch
    ref=Fleet()
    ref.lib.set_gate_speed(C.c_double(2.))
    sim=simulator()
    base=1140000000
    ref.sensor(1,.12);ref.window(starts(base),np.full(128,16))
    ref.reset(base,1.)
    reset(sim,base,1.)
    for j in range(11):
        for a,b in zip(ref.dump(True),sim.dump(True)):
            assert (a-b).abs().max().item()<1.e-5
        act=torch.tensor([.12,-.08,.07],dtype=torch.float32).repeat(128,1)
        for model in (ref,sim):model.advance(act,False)
    print('Unit excursion reproduces original observations and dynamics')
    # Test geometry on a development course only.
    check_scale(sim,base)

def check_scale(sim,b):
    reset(sim,b,1.)
    x,g=geometry(sim)
    reset(sim,b,1.6)
    y,f=geometry(sim)
    assert np.array_equal(x,y)
    assert np.max(np.abs(g[:,:,:4]-f[:,:,:4]))<1e-4
    assert np.max(np.abs(g[:,:,4:6]*1.6-f[:,:,4:6]))<1e-4
    assert np.max(np.abs(g[:,:,6]/1.6-f[:,:,6]))<1.e-4
    assert np.max(g[:,:,4:6])<.531 and np.min(g[:,:,3])>.594
    return g,f

def label():
    ROOT.mkdir(exist_ok=True)
    sim=simulator()
    with (ROOT/'motion.csv').open('w',newline='') as fh:
        out=csv.writer(fh)
        out.writerow(['course','gate','scale','x','center_y','center_z','usable_m','lateral_m','vertical_m','omega'])
        for b in BASES:
            for factor,table in zip(SCALES,check_scale(sim,b)):
                for i,lane in enumerate(table):
                    for k,r in enumerate(lane):out.writerow([b+i*7211,k+1,factor,*np.round(r,7)])

def run(mode,seed):
    from racer import deploy,components
    ROOT.mkdir(exist_ok=True)
    file=ROOT/f'{mode}-{seed}.csv'
    if file.exists():
        assert len(file.read_text().splitlines())==1+2*512
        return
    sim=simulator()
    w,net,p=components(mode,seed)
    with file.with_suffix('.tmp').open('w',newline='') as stream:
        log=csv.writer(stream)
        # The first 512 rows use the original amplitude, then the second 512
        # repeat their IDs with larger excursions. match() checks the order.
        log.writerow(['scale',*HEADER])
        class WithScale:
            def writerow(self,values):log.writerow([scale,*values])
        for scale in SCALES:
            sim.lib.set_excursion(C.c_double(scale))
            for b in BASES:
                deploy(sim,w,net,b,.12,starts(b),np.full(128,16),p,mode=mode)
                emit(WithScale(),sim,mode,seed,b,2.,16)
                stream.flush()
    file.with_suffix('.tmp').replace(file)
    print('excursion',mode,seed,'complete',flush=True)

def match(mode):
    import report
    groups={a:[] for a in SCALES}
    for seed in SEEDS:
        data=report.read(ROOT/f'{mode}-{seed}.csv')
        assert len(data)==1024
        for i,z in enumerate(SCALES):
            part=data[i*512:(i+1)*512]
            assert [(int(r['course']),int(r['start'])) for r in part]==LAYOUTS
            assert all(r['mode']==mode and int(r['seed'])==seed and float(r['scale'])==z and
                   float(r['speed'])==2. and int(r['gap'])==16 for r in part)
            groups[z]+=part
    class Panel(report.Trials):
        def __init__(self,g):
            def column(name,dtype=float):return np.array([dtype(r[name]) for r in g]).reshape(len(SEEDS),512)
            self.code=column('result',int)
            self.time=column('time')
            self.ok=self.code==1
            self.speed=column('x')/self.time
            self.gates=column('gates',int)
            assert np.all(self.ok==(self.gates==8)) and np.all(self.time>0) and np.all(self.time<=20.0001)
    return {a:Panel(q) for a,q in groups.items()}

def summarize():
    import report
    labels=report.read(ROOT/'motion.csv')
    assert len(labels)==8192
    rows=[]
    methods={m:match(m) for m in GROUP}
    paired=report.Paired()
    for scale in SCALES:
        group=[r for r in labels if float(r['scale'])==scale]
        assert [(int(r['course']),int(r['gate'])) for r in group]==[(c,k) for c,_ in LAYOUTS for k in range(1,9)]
        outside=sum(max(float(r['lateral_m']),float(r['vertical_m']))>float(r['usable_m']) for r in group)
        if scale==1.:assert outside==0
        else:assert 0<outside<len(group)
        trials={k:g[scale] for k,g in methods.items()}
        scores={k:t.stats() for k,t in trials.items()}
        diffs={k:paired.compare(trials['refined'],q) for k,q in trials.items() if k!='refined'}
        rows.append(dict(scale=scale,gates=len(group),outside=outside,scores=scores,paired=diffs))
        print('excursion',scale,'outside',outside,{k:v['finished'] for k,v in scores.items()})
    return dict(panels=rows,effect={k:paired.compare(x[1.6],x[1.]) for k,x in methods.items()})

def main():
    q=argparse.ArgumentParser()
    q.add_argument('--test',action='store_true')
    q.add_argument('--geometry',action='store_true')
    q.add_argument('--methods',choices=GROUP,nargs='+')
    args=q.parse_args()
    if args.test:self_test();return
    assert Path('frozen.json').exists()
    if args.geometry:label()
    if args.methods:
        for name in args.methods:
            for seed in SEEDS:run(name,seed)
    if not (args.geometry or args.methods):
        from report import write
        write('excursions.json',summarize())
if __name__=='__main__':main()
