"""Paired scoring across policy fits and *independent* drawn layouts.

Integer bootstrap multiplicities permit an exact order statistic by draw.
All interventions keep the seed, layout, dropout and policy pairing.
"""
import csv,math,hashlib
from pathlib import Path
import numpy as np
from course import HEADER,SEEDS
from rare_events import by_course
from .split import GRID,PRIMARY,FINAL,layouts

R=5000
N=len(FINAL)*128
DIR=Path('bounded')
RACES=DIR/'races'
ORDER=layouts(FINAL)
LAYOUTS=tuple(c for c,t in ORDER)
DRAWS_SEED=413455
def integer_mean(table):
    return float(np.mean(table,dtype=np.float64))

def interval(z):
    assert np.isfinite(z).all()
    return np.percentile(z,[2.5,97.5]).tolist()

def read_one(file,mode,seed,settings):
    rows={}
    # File position alone is insufficient. Also check the actual identities
    # written by the simulator and the complete deterministic outage schedule.
    with Path(file).open(newline='',encoding='utf-8') as f:
        reader=csv.reader(f)
        assert next(reader)==HEADER
        for v,gap in settings:
            block=np.empty((N,4),np.float64)
            for i,(course,start) in enumerate(ORDER):
                name,s,c,u,z,t,result,gates,m,x,margin=next(reader)
                assert (name,int(s),int(c),float(u),int(z),int(t))==(mode,seed,course,v,gap,start),[file,course]
                y,k,elapsed,dist=int(result),int(gates),float(m),float(x)
                assert y in (1,2,3,4) and 0<=k<=8 and (y==1)==(k==8)
                assert (y==3)==bool(margin) and (not margin or float(margin)<=0)
                assert 0<elapsed<=20. and abs(elapsed*200-round(elapsed*200))<1.e-5
                assert y!=4 or elapsed==20.
                assert np.isfinite(dist)
                block[i]=[k,y,elapsed,dist]
            rows[v,gap]=block
        assert next(reader,None) is None
    return rows

def load(mode,settings=GRID):
    fields={k:[] for k in settings}
    for seed in SEEDS:
        rows=read_one(RACES/f'{mode}-{seed}.csv',mode,seed,settings)
        for k,block in rows.items():
            fields[k].append(block)
    return {k:Panel(np.stack(data,axis=0)) for k,data in fields.items()}

class Panel:
    def __init__(self,raw):
        self.gates=raw[:,:,0].astype(int)
        self.code=raw[:,:,1].astype(int)
        self.ok=self.code==1
        self.time=raw[:,:,2]
        self.speed=raw[:,:,3]/self.time
        assert np.all((self.gates==8)==self.ok)
    def summary(self):
        ok=self.ok
        n=ok.size
        times=np.sort(self.time[ok])
        def q(alpha):
            i=math.ceil(n*alpha)
            return float(times[i-1]) if len(times)>=i else None
        return dict(n=n,seeds=len(ok),layouts=ok.shape[1],byCourse=by_course(ok),finished=int(ok.sum()),
            perSeed=ok.sum(1).tolist(),pct=100*integer_mean(ok),pctSD=float(100*ok.mean(1).std(ddof=1)),
            gates=integer_mean(self.gates),gateSD=float(self.gates.mean(1).std(ddof=1)),
            gateMeans=self.gates.mean(1).tolist(),total=int(self.gates.sum()),
            missed=int((self.code==3).sum()),bounds=int((self.code==2).sum()),timeout=int((self.code==4).sum()),
            forward=integer_mean(self.speed[ok]) if ok.any() else None,
            seconds=integer_mean(times) if len(times) else None,t50=q(.50),t90=q(.90),t95=q(.95))

class Crossed:
    def __init__(self,n=N,s=len(SEEDS),r=R):
        self.n=n
        self.s=s
        self.r=r
        rng=np.random.default_rng(DRAWS_SEED)
        self.seed=rng.multinomial(s,np.full(s,1./s),size=r).astype('i2')
        self.layout=rng.multinomial(n,np.full(n,1./n),size=r).astype('i2')
        assert np.all(self.layout.sum(axis=1)==n) and np.all(self.seed.sum(axis=1)==s)
    def mean(self,z):
        # Use the same indices for every policy and every intervention.
        assert z.shape==(self.s,self.n)
        out=np.empty(self.r)
        for i in range(0,self.r,96):
            a=self.seed[i:i+96].astype(float)@z
            out[i:i+96]=np.sum(a*self.layout[i:i+96],axis=1)
        return out/(self.n*self.s)
    def times(self,observations,q=.90):
        values=np.where(observations.ok,observations.time,np.inf).ravel()
        order=np.argsort(values)
        i,j=np.divmod(order,self.n)
        results=np.empty(self.r)
        count=math.ceil(q*self.n*self.s)
        for p in range(0,self.r,72):
            w=self.seed[p:p+72,i]*self.layout[p:p+72,j]
            rank=(np.cumsum(w,axis=1,dtype='i4')>=count).argmax(axis=1)
            results[p:p+len(rank)]=values[order[rank]]
        return results
    def comparison(self,a,b):
        win=a.ok&~b.ok
        lose=b.ok&~a.ok
        both=a.ok&b.ok
        dt=a.time-b.time
        df=a.ok.astype(int)-b.ok.astype(int)
        dg=a.gates-b.gates
        assert int(win.sum()-lose.sum())==int(df.sum())
        den=self.mean(both)
        use=den>0
        ratio=self.mean(both*dt)[use]/den[use]
        def mean_time(x):return integer_mean(x[both]) if both.any() else None
        def subset(mask):
            if not mask.any():return None
            return integer_mean(dt[mask])
        return dict(won=int(win.sum()),lost=int(lose.sum()),both=int(both.sum()),
            layouts=int(both.any(axis=0).sum()),ours=mean_time(a.time),other=mean_time(b.time),
            delta=mean_time(dt),timeCI=interval(ratio) if ratio.size else None,finite=int(use.sum()),
            gates=integer_mean(dg),gateCI=interval(self.mean(dg)),finish=100*integer_mean(df),
            finishCI=interval(100*self.mean(df)),
            bySeed=[subset(both&(np.arange(self.s)[:,None]==k)) for k in range(self.s)],
            omitSeed=[subset(both&(np.arange(self.s)[:,None]!=k)) for k in range(self.s)],
            faster=int(((dt<0)&both).sum()),ties=int(((dt==0)&both).sum()))
    def reliability(self,a,b):
        valid=np.isfinite(a)&np.isfinite(b)
        return dict(paired90N=int(valid.sum()),paired90CI=interval(a-b) if valid.all() else None)

def time_ci(draws):
    a=np.sort(draws)
    # Use the empirical quantile function, including infinite failures.
    return [float(x) if np.isfinite(x) else None
            for x in (a[math.ceil(.025*len(a))-1],a[math.ceil(.975*len(a))-1])]
