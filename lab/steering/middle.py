"""Compare the last forecast and estimated equilibrium on held-back development logs."""
import csv,ctypes,json,math,time
from pathlib import Path
import torch
import numpy as np
from fleet import Fleet
from crossgate.observer import advance
from refit.locks import verify,h
from crossgate.platforms import inputs
from refit.validation_trace.compare import rows,run_one

HOME=Path('steering')
OUT=HOME/'middle.csv'
OLD=Path('refit/validation_trace/log.csv')
FIELDS='rule seed course speed gap gate pass offset tick horizon views age count inPair q radius clearance fy fz by bz'.split()

def score():
    torch.set_num_threads(1)
    begin=time.perf_counter()
    doc=verify('search')
    sim=Fleet()
    assert inputs(sim)==doc['machine'] and h(sim.lib._name)==doc['simulator']
    lookup={}
    with OLD.open(newline='') as f:
        for z in csv.DictReader(f):
            key=(z['rule'],int(z['seed']),int(z['course']),int(z['gate']),int(z['frame']))
            if z['dy']:lookup[key]=(float(z['dy']),float(z['dz']))
    cases=[(k,d) for k,d in rows().items() if int(d['miss'])>0]
    assert len(cases)==13 and not OUT.exists()
    part=OUT.with_suffix('.working')
    matches=0
    count=0
    target=torch.empty(128,8,3)
    with part.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(FIELDS)
        for key,row in cases:
            rule,s,b,speed,q=key
            meta,cross,logs=run_one(sim,key,row)
            # The simulator clock has stopped at the end of each lane.
            # Compute true centers only after control on all lanes is complete.
            for i,j in zip(*np.where(cross[:,:,0]>0),strict=True):
                i,j=int(i),int(j)
                c=b+7211*i
                t,ey,ez,r,m=cross[i,j]
                end=round(float(meta[i,3])*200.)/200.
                sim.lib.future_labels(ctypes.c_double(t-end),ctypes.c_void_p(target.data_ptr()))
                actual=target[i,j,1:].clone()
                assert abs(m-r+.10+math.hypot(ey,ez))<1.e-7
                clock=math.ceil(t*10.-1.e-8)
                for period in (4,7,11):
                    idx=clock-period
                    if idx<0:continue
                    vel,hist,status,num,passed,cmd,active,plan,spread=logs[idx]
                    k=int(passed[i])
                    n=int(num[i,j])
                    seen,age=status[i,j].tolist()
                    assert k<=j and (n>0)==(seen>.5)
                    available=j-k<2
                    upper=float(spread[i,j-k]) if available and n else ''
                    ahead=t-.1*idx
                    state=hist[i,j]
                    result=['']*4
                    if n:
                        at=advance(state,torch.tensor([ahead]))
                        by=state[1:3]-state[5:7]
                        result=[*(at[1:3]-actual).tolist(),*(by-actual).tolist()]
                        if m<0:
                            old=lookup[rule,s,c,j+1,idx]
                            assert np.allclose(old,result[:2],atol=1.e-7,rtol=0.)
                            matches+=1
                    w.writerow([rule,s,c,speed,q,j+1,int(m>=0),period,idx,ahead,n,
                               round(age,3) if n else '',j-k+1,int(available),upper,r,m,*result])
                    count+=1
            f.flush()
            print(rule,s,b,count,round(time.perf_counter()-begin,2),flush=True)
    assert matches>21
    print('exact checks',matches)
    part.rename(OUT)

def report():
    with OUT.open(newline='') as f:
        data=[r for r in csv.DictReader(f) if r['fy'] and int(r['inPair'])]
    print('offset / seen group / pass / blend / n / mean / P99 in cm / outside aperture')
    for t in (4,7,11):
        for group in ('all','short'):
            for result in (0,1):
                use=[r for r in data if int(r['offset'])==t and int(r['pass'])==result and
                     (group=='all' or (6<=int(r['views'])<=12 and float(r['age'])>=.4))]
                if not use:continue
                x=np.array([[float(r[n]) for n in ('fy','fz','by','bz','radius')] for r in use])
                for ratio in (0.,.25,.50,.75,1.):
                    delta=np.linalg.norm((1.-ratio)*x[:,:2]+ratio*x[:,2:4],axis=1)
                    print(t,group,result,ratio,len(x),round(delta.mean()*100.,2),
                          round(np.quantile(delta,.99)*100.,2),sum(delta>x[:,4]-.1))

if __name__=='__main__':
    if not OUT.exists():score()
    report()
