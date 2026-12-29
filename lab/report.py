"""Create the article's tables and plots from immutable race and training logs."""
from variants import ADDITIONAL,STUDENTS
from collections import defaultdict
import csv, math, json
from pathlib import Path
import numpy as np
from course import SEEDS,BASES,CONDITIONS,starts,HEADER

MODES=('stock','small','legacy','previous','width','initial','mpc','reliable','ppo','dreamer','motion','critic','flight',*STUDENTS,
       'fixed','direct','planinitial','planppo','planmotion','plancritic','planwidth',
       'oldjoint','oldppo','oldmotion','noprior','noclimb','staticpos','noaim','nobias','noage','noguard','norisk','tunedppo','tunedmotion','firstplan','learned','fittedhead','sameclock','noanchor','nolateral','noprogress','nocruise','awareppo','awaremotion',*ADDITIONAL,'refined')
SINGLE=('stock',)
SHORT=tuple(k for k in MODES if k not in ('mpc','reliable','ppo','dreamer','motion','flight',*STUDENTS,'tunedppo','tunedmotion','firstplan','learned','fittedhead','sameclock','noanchor','nolateral','awareppo','awaremotion',*ADDITIONAL,'refined','norisk','noguard'))
LAYOUTS=[(base+lane*7211,int(t)) for base in BASES for lane,t in enumerate(starts(base))]
L=len(LAYOUTS)
assert L==len(set(i for i,t in LAYOUTS))==512
R=5000

def read(file):
    with Path(file).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def write(path,data):
    Path(path).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n',encoding='utf8')

class Trials:
    """All arrays in seed-major order. One row for each fixed controller."""
    def __init__(self,mode,rows):
        nseed=1 if mode in SINGLE else len(SEEDS)
        assert [(int(r['course']),int(r['start'])) for r in rows]==LAYOUTS*nseed
        def col(name,dtype=float):return np.array([dtype(r[name]) for r in rows]).reshape(nseed,L)
        self.gates=col('gates',int)
        self.time=col('time')
        self.speed=col('x')/self.time
        code=col('result',int)
        assert np.all((code>=1)&(code<=4)) and np.all((self.time>0)&(self.time<=20.001))
        assert np.all((self.gates>=0)&(self.gates<=8))
        self.ok=code==1
        assert np.all(self.ok==(self.gates==8))
        self.rows=rows
        self.code=code

    def stats(self):
        from rare_events import by_course
        ok=self.ok
        times=np.sort(self.time[ok])
        def sd(v):return float(v.mean(axis=1).std(ddof=1)) if len(ok)>1 else None
        def t(q):
            n=math.ceil(q*ok.size)
            return float(times[n-1]) if len(times)>=n else None
        return dict(n=ok.size,seeds=len(ok),courses=by_course(ok),gates=float(self.gates.mean()),sd=sd(self.gates),
            finished=int(ok.sum()),pct=100*float(ok.mean()),pctSD=sd(100.*ok),
            perSeed=ok.sum(axis=1).tolist(),gateMeans=self.gates.mean(axis=1).tolist(),
            seconds=float(times.mean()) if len(times) else None,
            forward=float(self.speed[ok].mean()) if len(times) else None,
            t50=t(.5),t90=t(.9),t95=t(.95),
            missed=int((self.code==3).sum()),bounds=int((self.code==2).sum()),timeout=int((self.code==4).sum()))

def load(mode):
    groups=defaultdict(list)
    conditions=[key for key in CONDITIONS if mode not in SHORT or key[1]==16]
    for seed in ([0] if mode in SINGLE else SEEDS):
        path=Path(f'dreamer-{seed}/scores.csv' if mode=='dreamer' else f'scores/{mode}-{seed}.csv')
        rows=read(path)
        assert list(rows[0])==HEADER and len(rows)==len(conditions)*L,path
        for i,r in enumerate(rows):
            condition=float(r['speed']),int(r['gap'])
            assert condition==conditions[i//L] and r['mode']==mode and int(r['seed'])==seed,path
            groups[condition].append(r)
    return {key:Trials(mode,rows) for key,rows in groups.items()}

class Paired:
    def __init__(self):
        rng=np.random.default_rng(1431)
        self.w=rng.multinomial(L,np.ones(L)/L,R).astype(float)/L
        self.s=rng.multinomial(5,[.2]*5,R).astype(float)/5

    def dist(self,x):
        # Each bootstrap replicate samples seed indices and course indices
        # independently, then applies both lists to both controllers.
        return np.einsum('rs,si,ri->r',self.s,x,self.w,optimize=False)

    def time_draws(self,trials,q=.90):
        # Weighted order statistics for all starts, failures at infinity. Use
        # integer resampling counts so the 90th percentile is never interpolated.
        times=np.broadcast_to(np.where(trials.ok,trials.time,np.inf),(5,L)).ravel()
        order=np.argsort(times)
        threshold=math.ceil(5*L*q)
        res=np.empty(R)
        for j in range(0,R,100):
            runs=self.s[j:j+100]*5
            layout=self.w[j:j+100]*L
            counts=np.rint(runs[:,:,None]*layout[:,None,:]).astype(np.int16).reshape(len(runs),-1)
            idx=(counts[:,order].cumsum(axis=1,dtype=np.int32)>=threshold).argmax(1)
            res[j:j+len(runs)]=times[order[idx]]
        return res

    def compare(self,a,b):
        win=a.ok&~b.ok
        lose=b.ok&~a.ok
        common=a.ok&b.ok
        assert int(win.sum()-lose.sum())==int(a.ok.sum())-int(b.ok.sum())*(5//len(b.ok))
        def ci(x):return np.nanpercentile(x,[2.5,97.5]).tolist()
        def mean(x):return float(x.mean()) if len(x) else None
        gates=a.gates-b.gates
        diff=100.*(a.ok.astype(float)-b.ok)
        weights=self.dist(common)
        dt=a.time-b.time
        paired=self.dist(common*dt)
        ratio=np.divide(paired,weights,out=np.full_like(paired,np.nan),where=weights>0)
        return dict(finishDiff=float(diff.mean()),finishCI=ci(self.dist(diff)),gateDiff=float(gates.mean()),
             gateCI=ci(self.dist(gates)),won=int(win.sum()),lost=int(lose.sum()),
             both=int(common.sum()),courses=int(common.any(0).sum()),ours=mean(a.time[common]),
             other=mean(np.broadcast_to(b.time,common.shape)[common]),delta=mean(dt[common]),
             timeCI=ci(ratio) if np.isfinite(ratio).any() else None)

def history():
    old=[r for r in read('historical-small.csv') if float(r['speed'])==2. and int(r['seed'])<=64]
    arr=[old,read('historical-large.csv'),read('repeat.csv')]
    key=lambda g:[(r['seed'],r['course']) for r in g]
    assert len(set(key(old)))==768 and key(arr[0])==key(arr[1])==key(arr[2])
    counts=[sum(r.get('result',r.get('code'))=='1' for r in group) for group in arr]
    return counts

def training():
    summary={}
    for mode in ('flight','motion','critic','ppo','dreamer','width','small','legacy'):
        checkpoints=[];elapsed=[];decisions=[]
        path=Path('.')
        if mode in ('small','legacy','width'):
            path=Path(mode)
            if not path.exists():path=Path('../diff-fast' if mode=='small' else '../diff-scale')
        for seed in SEEDS:
            tag=mode if mode in ('ppo','dreamer','critic','motion') else 'flight'
            data=read(path/f'{tag}-{seed}/train.csv')
            assert len(data)==(12 if mode=='small' else 8)
            best=min(data,key=lambda r:float(r.get('objective',r['cost'])))
            checkpoints.append(int(best['round']))
            elapsed.append(float(data[-1]['seconds' if mode=='dreamer' else 'wall']))
            decisions.append(sum(int(r['decisions']) for r in data))
        summary[mode]=dict(rounds=checkpoints,decisions=decisions,elapsed=elapsed)
    for key,width in [('observer',320),('control',96)]:
        log=[read(f'gate-{width}-{seed+100}.csv') for seed in SEEDS]
        best=[min(data,key=lambda r:float(r['val'])) for data in log]
        assert all(int(a[-1]['step'])==8000 for a in log)
        summary[key]=dict(step=[int(v['step']) for v in best],updates=8000,
            seconds=sum(float(d[-1]['seconds']) for d in log),
            val=[float(v['val']) for v in best],meanFinal=float(np.mean([float(v['h20_m']) for v in best])),
            reserveMiB=max(int(float(d[-1]['peak_MiB'])) for d in log))
    summary['feedback']={}
    for mode in ('flight','motion','ppo'):
        log=[read(f'{mode}-{seed}/search.csv') for seed in SEEDS]
        valid=[read(f'{mode}-{seed}/validation.csv') for seed in SEEDS]
        best=[max(q,key=lambda r:(int(r['gates']),int(r['finish']),-float(r['mean_time']))) for q in valid]
        assert all(len(q)==18 for q in log)
        assert all(len(q)==4 and int(q[-1]['step'])==18 for q in valid)
        for s,r in zip(SEEDS,best):
            chosen=np.load(f'{mode}-{s}/feedback.npy',allow_pickle=False)
            assert np.allclose(chosen,[float(x) for x in list(r.values())[-16:]])
        selected=[]
        for seed,params in zip(SEEDS,valid):
            trials=read(f'{mode}-{seed}/selection.csv')
            assert len(trials)==16
            def score(key):
                subset=[r for r in trials if r['step']==key]
                assert len(subset)==4 and sum(int(r['n']) for r in subset)==512
                g,n,t=[sum(float(row[k]) for row in subset) for k in ['gates','finish','time']]
                return g,n,-t/max(1,n)
            chosen=max(params,key=lambda d:score(d['step']))
            assert np.allclose(np.load(f'{mode}-{seed}/selected.npy',allow_pickle=False),
                               [float(x) for x in list(chosen.values())[-16:]])
            selected.append({'step':int(chosen['step']),'gates':int(score(chosen['step'])[0]),
                             'finishes':int(score(chosen['step'])[1]),'wall':float(trials[-1]['wall'])})
        summary['feedback'][mode]=dict(selected=selected,step=[int(v['step']) for v in best],
             seconds=[float(q[-1]['wall']) for q in valid],
             starts=[sum(int(k['starts']) for k in q) for q in log],
             decisions=[sum(int(k['decisions']) for k in q) for q in log])
    head=[read(f'envelope-{s+100}.csv') for s in SEEDS]
    best=[min(rows,key=lambda q:float(q['val'])) for rows in head]
    assert all(len(r)==18 and int(r[-1]['step'])==4096 for r in head)
    summary['confidence']=dict(steps=[int(row['step']) for row in best],
            val=[float(row['val']) for row in best],
            wall=sum(float(r[-1]['seconds']) for r in head),
            cover=[float(row['arrival90']) for row in best])
    return summary
