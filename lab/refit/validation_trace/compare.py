"""Look up the layouts behind repeated misses in the tuning logs."""
import csv,ctypes,json,math,time
from pathlib import Path
import torch
import numpy as np
from refit.validation import TRIALS,PROFILES,groups,PARTS,policy
from refit.recovery import pilot
from refit.locks import verify,h
from crossgate.observer import advance
from crossgate.platforms import inputs
from course import starts
from fleet import Fleet
from feedback import hits
from bounded.development import COLS,score

ROOT=Path('tracechecks')
FIELDS='rule seed base course lane peak gap cut gate gates code time from_return radius extra ey ez frame left n age dx dy dz vx vy vz forward side vertical braked t1 t2 q1 q2'.split()

def rows():
    dev={}
    for k,(m,a,s) in enumerate(groups()):
        if m!='joint':continue
        p=PARTS/f'{k:03d}.csv'
        with p.open() as f:t=list(csv.DictReader(f))
        for r,(base,v,g) in zip(t,TRIALS,strict=True):
            assert (r['mode'],r['candidate'],int(r['seed']))==(m,a,s)
            assert (int(r['base']),float(r['speed']),int(r['gap']))==(base,v,g)
            dev[a,s,base,v,g]=r
    assert len(dev)==len(PROFILES)*5*len(TRIALS)
    return dev

def run_one(sim,key,row):
    a,s,base,v,g=key
    logs=[]
    def observe(t,x,command,tape,active):
        assert t==len(logs)
        logs.append(tuple(z.clone() for z in (x.state[:,7:10],x.history[:,:,:8],
           x.history[:,:,-2:],x.all_counts,x.passed,command,active,tape.t,tape.spread)))
    call=pilot(policy('joint',a),s,observe)
    meta=call(sim,base,v,g)
    cross=hits(sim).copy()
    stats=np.array([float(row[k]) for k in COLS])
    assert np.array_equal(score(meta,cross),stats)
    assert call.info==[int(row[k]) for k in ('offered','used','braked')]
    return meta,cross,logs

def detail(sim,key,summary,indices):
    a,s,base,v,g=key
    meta,cross,logs=summary
    target=torch.empty(128,8,3)
    for i,j in indices:
        result=int(meta[i,1])
        cleared=int(meta[i,2])
        assert cleared>=j
        t,ey,ez,rad,margin=cross[i,j]
        # The simulator pauses each completed lane separately. Query after all commands.
        clock=round(float(meta[i,3])*200.)/200.
        assert .1<t<clock+.000001
        sim.lib.future_labels(ctypes.c_double(t-clock),ctypes.c_void_p(target.data_ptr()))
        gate=target[i,j].clone()
        cut=int(starts(base)[i])
        restore=t-(cut+g)*.1 if g else ''
        assert abs(rad-.1-math.hypot(ey,ez)-margin)<1.e-7
        assert (margin<0)==(result==3 and j==cleared)
        last=min(len(logs)-1,math.ceil(t*10.-1.e-8)-1)
        for z in range(max(0,last-21),last+1):
            vel,hist,status,counts,passed,cmd,active,plan,spread=logs[z]
            assert passed[i]<=j
            n=int(counts[i,j])
            seen,age=status[i,j].tolist()
            assert (seen>.5)==(n>0)
            err=['','','']
            if n>0:
                y=advance(hist[i,j],torch.tensor([t-z*.1]))
                err=(y[:3]-gate).tolist()
            out=[a,s,base,base+7211*i,i,v,g,cut,j+1,cleared,result,t,restore,rad,margin,ey,ez,
                 z,t-z*.1,n,round(age,3) if n else '',*err,*vel[i].tolist(),*cmd[i].tolist(),
                 int(active[i]),*plan[i].tolist(),*spread[i].tolist()]
            assert len(out)==len(FIELDS)
            yield out

def main():
    torch.set_num_threads(1)
    doc=verify('search')
    sim=Fleet()
    assert inputs(sim)==doc['machine'] and h(sim.lib._name)==doc['simulator']
    table=rows()
    # Repeat every baseline or treatment that missed on the joint actor.
    # The whole matched batch is replayed each time and must match all metrics.
    keys=[k for k,r in table.items() if int(r['miss'])>0]
    assert not (ROOT/'log.csv').exists()
    print('miss batches',len(keys),flush=True)
    start=time.perf_counter()
    with (ROOT/'log.working').open('x',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(FIELDS)
        measurements=[]
        for k in keys:
            r=table[k]
            raw=run_one(sim,k,r)
            m=raw[0]
            idx=[(int(i),int(m[i,2])) for i in np.flatnonzero(m[:,1]==3)]
            assert len(idx)==int(r['miss'])
            writer.writerows(detail(sim,k,raw,idx))
            file.flush()
            measurements.append({'key':k,'batchMiss':len(idx),'elapsed':time.perf_counter()-start})
            print(k[0],k[1],k[2],idx,round(measurements[-1]['elapsed'],2),flush=True)
    verify('search')
    (ROOT/'log.working').rename(ROOT/'log.csv')
    with (ROOT/'run.json').open('x') as f:
        json.dump(dict(checks=measurements,sha256=h(ROOT/'log.csv'),elapsed=time.perf_counter()-start),f,indent=1)
if __name__=='__main__':main()
