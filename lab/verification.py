"""Extra independent reliability panel for the closest controllers.

Same course stride, wind, view loss and control limits as the main experiment.
One record per seed, layout and blackout duration.
"""
from variants import ADDITIONAL
from pathlib import Path
import argparse,math,csv,json
import numpy as np
from course import SEEDS,HEADER,starts,emit,BASES,PILOT_BASES

EXTRA=tuple(1610000000+2000000*i for i in range(12))
STEPS=(16,20)
CONTROLLERS=('refined','firstplan','tunedppo','tunedmotion','awareppo','awaremotion','fittedhead',*ADDITIONAL)
LAYOUTS=[(base+7211*i,int(z)) for base in EXTRA for i,z in enumerate(starts(base))]
N=len(LAYOUTS)
assert len(set(j for j,_ in LAYOUTS))==N==1536
assert not {j for j,_ in LAYOUTS}&{base+i*7211 for i in range(128) for base in (*BASES,*PILOT_BASES)}

def run(mode,seed):
    from racer import Fleet,deploy,components,C
    out=Path('verification')
    out.mkdir(exist_ok=True)
    dest=out/f'{mode}-{seed}.csv'
    if dest.exists():
        assert sum(1 for line in dest.open())==1+2*N
        return
    sim=Fleet()
    w,net,p=components(mode,seed)
    sim.lib.set_gate_speed(C.c_double(2.))
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow(HEADER)
        for span in STEPS:
            for base in EXTRA:
                deploy(sim,w,net,base,.12,starts(base),np.full(128,span),p,mode=mode)
                emit(log,sim,mode,seed,base,2.,span)
                f.flush()
    dest.with_suffix('.tmp').replace(dest)
    print('verification',mode,seed,'complete',flush=True)

def data(name):
    records={z:[] for z in STEPS}
    for seed in SEEDS:
        with open(f'verification/{name}-{seed}.csv') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==2*N
        for i,z in enumerate(STEPS):
            part=rows[i*N:(i+1)*N]
            assert [(int(r['course']),int(r['start'])) for r in part]==LAYOUTS
            assert all(r['mode']==name and int(r['seed'])==seed and int(r['gap'])==z and float(r['speed'])==2. for r in part)
            assert all((int(r['result'])==1)==(int(r['gates'])==8) for r in part)
            records[z].append([[int(r['gates']),int(r['result'])==1,float(r['time']),float(r['x']),int(r['result'])] for r in part])
    return {k:np.array(v) for k,v in records.items()}

def summarize():
    from rare_events import by_course
    by={k:data(k) for k in CONTROLLERS}
    rng=np.random.default_rng(74479)
    sc=rng.multinomial(5,[.2]*5,5000)/5.
    out=[]
    for gap in STEPS:
        a=by['refined'][gap]
        row={}
        for key,values in by.items():
            good=values[:,:,1]>0
            times=np.sort(values[:,:,2][good])
            ix=math.ceil(.9*good.size)-1
            row[key]=dict(n=int(good.size),courses=by_course(good),gates=float(values[:,:,0].mean()),
                          total=int(values[:,:,0].sum()),finished=int(good.sum()),perSeed=good.sum(1).tolist(),
                          mean=float(times.mean()),forward=float((values[:,:,3]/values[:,:,2])[good].mean()),
                          missed=int((values[:,:,4]==3).sum()),bounds=int((values[:,:,4]==2).sum()),
                          timeout=int((values[:,:,4]==4).sum()),t90=float(times[ix]) if len(times)>ix else None)
        draws={k:[] for k in CONTROLLERS[1:]}
        for i in range(0,5000,200):
            wl=rng.multinomial(N,np.full(N,1/N),200)/N
            def avg(x):return np.einsum('rs,ri,si->r',sc[i:i+200],wl,x,optimize=False)
            for k in draws:
                b=by[k][gap]
                ok=(a[:,:,1]*b[:,:,1]).astype(bool)
                t=a[:,:,2]-b[:,:,2]
                draws[k].append(np.stack([avg(a[:,:,0]-b[:,:,0]),100*avg(a[:,:,1]-b[:,:,1]),avg(t*ok)/avg(ok)],axis=1))
        for k,d in draws.items():
            b=by[k][gap]
            ci=np.quantile(np.concatenate(d),[.025,.975],axis=0).T
            ok=(a[:,:,1]*b[:,:,1]).astype(bool)
            row[k].update(gateCI=ci[0].tolist(),finishCI=ci[1].tolist(),timeCI=ci[2].tolist(),
                pairs=int(ok.sum()),dt=float((a[:,:,2]-b[:,:,2])[ok].mean()))
        out.append(dict(gap=gap/10,stats=row))
        for key,x in row.items():
            print(gap,key,x['finished'],x['total'],x['t90'],np.round(x.get('gateCI',[]),5))
    Path('verification.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--methods',nargs='+',choices=CONTROLLERS)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    opts=p.parse_args()
    assert Path('frozen.json').is_file()
    if opts.methods:
        for mode in opts.methods:
            for seed in opts.seeds:run(mode,seed)
    else:summarize()
