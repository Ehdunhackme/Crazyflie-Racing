"""Forecast the next two gates on the actual racing prefixes.

Use the unmodified joint policy. Re-score the saved observation prefixes, with
no condition on survival beyond the cut. Do not add these repeats to the race
count. All labels are read after predictions, by replaying the gate generator.
"""
from course import BASES,SEEDS,starts
from pathlib import Path
from report import LAYOUTS,Paired
import csv,json,math,sys
import numpy as np

METHODS=('gru320','gru96','bank','velocity')
HORIZONS=tuple(range(21))
HEADER=['seed','course','start','slot','gate','status','sightings','age_ticks']+[
    method+'_'+str(t) for method in METHODS for t in HORIZONS]

def observed(sim,w,a,p,seed,base):
    import torch,ctypes as C
    from racer import deploy,N
    first=starts(base)
    last=first-1
    images=[]
    done=np.zeros(N,dtype=bool)
    passed=np.zeros(N,dtype=int)
    def save(t,s,g,u,k,live,action):
        if t>int(last.max()):return
        images.append(sim.dump())
        cut=(t==last)
        done[cut]=~live.numpy()[cut]
        passed[cut]=k.numpy()[cut]
    sim.lib.set_gate_speed(C.c_double(2.))
    deploy(sim,w,a,base,.12,first,np.full(N,16),p,mode='refined',callback=save)
    assert len(images)==int(last.max())+1
    return first,last,images,done,passed

def verify_replay(sim,seed,base):
    # A second commanded flight is only a logging pass. Require numerical
    # agreement on every outcome before reporting any diagnostic.
    from course import emit
    import io
    buf=io.StringIO()
    emit(csv.writer(buf),sim,'refined',seed,base,2.,16)
    block=list(csv.reader(io.StringIO(buf.getvalue())))
    with open(f'scores/refined-{seed}.csv') as src:
        logs=[r for r in csv.reader(src) if r[0]=='refined' and int(r[2])>=base and
              int(r[2])<=base+127*7211 and float(r[3])==2. and int(r[4])==16]
    assert len(logs)==len(block)==128
    for raw,again in zip(logs,block,strict=True):
        assert [float(v) for v in raw[1:10]]==[float(v) for v in again[1:10]],(raw,again)
        assert raw[10:]==again[10:]

def gate_paths(sim,base):
    from pilot import N
    import ctypes as C
    sim.reset(base,1.)
    truth=np.empty((64,N,8,3),np.float32)
    for t,y in enumerate(truth):
        sim.lib.future_labels(C.c_double(.1*t),C.c_void_p(y.ctypes.data))
    # Exact centers at the reset, independent of any camera fits.
    assert np.allclose(sim.dump(True)[1].numpy()[:,:,:3],truth[0],atol=2e-6,rtol=0)
    return truth

def learned(model,width,frames,cut,lane,gate):
    import torch,world
    from pilot import observe_world,N
    original=world.H,world.W
    try:
        world.H,world.W=width,width+13
        s=torch.zeros(N,8,world.W)
        snapshot=torch.zeros(len(lane),world.W)
        copied=np.zeros(len(lane),dtype=bool)
        for t,x in enumerate(frames):
            s=observe_world(model,s,x)
            ii=np.flatnonzero(cut==t)
            if len(ii):
                snapshot[ii]=s[lane[ii],gate[ii]]
                copied[ii]=True
        assert copied.all() and snapshot[:,-2].bool().all()
        path=[]
        for _ in HORIZONS:
            path.append(snapshot[:,:3].numpy())
            snapshot=model.step(snapshot)
        return np.stack(path,axis=1)
    finally:
        world.H,world.W=original

def estimate(frames,last,done,passed,models):
    from harmonic import predict
    n=len(last)
    valid=np.arange(2*n)
    lane,slot=valid//2,valid%2
    gate=passed[lane]+slot
    cut=last[lane]
    sky=np.stack([x.numpy() for x in frames])
    status=np.where(done[lane],'ended',np.where(gate<8,'unseen','none'))
    count=np.zeros(2*n,dtype=int)
    age=np.full(2*n,-1,dtype=int)
    for j in np.flatnonzero(status=='unseen'):
        ids=np.flatnonzero(sky[:cut[j]+1,lane[j],22+6*gate[j]])
        if len(ids):
            status[j]='seen'
            count[j]=len(ids)
            age[j]=cut[j]-ids[-1]
    i=np.flatnonzero(status=='seen')
    output=np.full((len(lane),len(METHODS),len(HORIZONS),3),np.nan)
    for k,(w,width) in enumerate(models):
        output[i,k]=learned(w,width,frames,cut[i],lane[i],gate[i])
    for t in np.unique(cut[i]):
        selected=i[cut[i]==t]
        rows,ids=lane[selected],gate[selected]
        # The bank only receives this prefix. The velocity control uses
        # the current tracker position and the two fitted velocity components.
        out=predict(sky[:t+1],rows,ids)
        output[selected,2]=out.transpose(1,0,2)
        state=sky[t,rows,17:].reshape(len(rows),8,6)[np.arange(len(rows)),ids]
        p=state[:,:3]+sky[t,rows,:3]
        v=np.column_stack((np.zeros(len(rows)),state[:,3:5]))
        output[selected,3]=p[:,None]+v[:,None]*(.1*np.arange(len(HORIZONS)))[None,:,None]
    assert np.isfinite(output[i]).all()
    return lane,slot,gate,cut,status,count,age,output

def measure(sim,seed,base,validate=True):
    from racer import components
    from horizon import fetch
    import torch
    with torch.no_grad():
        w,a,p=components('refined',seed)
        first,last,frames,done,passed=observed(sim,w,a,p,seed,base)
        if validate:verify_replay(sim,seed,base)
        args=estimate(frames,last,done,passed,[(w,320),(fetch(96,seed),96)])
        lane,slot,gate,cut,status,count,age,pred=args
        # Determine every target ID and finish every forecast before accessing
        # the generator. A crossing or miss after the prefix is irrelevant.
        truth=gate_paths(sim,base)
        for j,l in enumerate(lane):
            row=[seed,base+l*7211,first[l],slot[j]+1,gate[j]+1 if gate[j]<8 else '',
                 status[j],count[j],age[j] if count[j] else '']
            if status[j]=='seen':
                exact=truth[cut[j]+np.arange(21),l,gate[j]]
                errors=np.linalg.norm(pred[j]-exact[None],axis=-1)
                row+=np.round(errors,7).reshape(-1).tolist()
            else:row+=['']*(len(HEADER)-len(row))
            assert len(row)==len(HEADER)
            yield row

def generate(dev=False):
    from pilot import Fleet
    if not dev:assert Path('frozen.json').is_file()
    sim=Fleet()
    folder=Path('precut')
    if not dev:folder.mkdir(exist_ok=True)
    for seed in (SEEDS[:1] if dev else SEEDS):
        file=folder/f'forecast-{seed}.csv'
        if not dev and file.exists():continue
        records=[]
        for base in ((1140000000,) if dev else BASES):
            records.extend(measure(sim,seed,base,validate=not dev))
        visible=[r for r in records if r[5]=='seen']
        print(seed,'seen',len(visible),'of',len(records),'mean 2s error',np.mean([r[28] for r in visible]))
        if dev:return
        with file.with_suffix('.tmp').open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(HEADER)
            wr.writerows(records)
        file.with_suffix('.tmp').replace(file)

def summarize():
    rows=[]
    for seed in SEEDS:
        with open(f'precut/forecast-{seed}.csv') as f:
            rd=csv.DictReader(f)
            assert rd.fieldnames==HEADER
            batch=list(rd)
        assert [(int(r['seed']),int(r['course']),int(r['start']),int(r['slot'])) for r in batch]==[
            (seed,c,t,j) for c,t in LAYOUTS for j in (1,2)]
        rows.extend(batch)
    for r in rows:
        seen=r['status']=='seen'
        assert seen==(int(r['sightings'])>0)==bool(r['age_ticks'])
        assert seen==all(r[k]!='' for k in HEADER[8:])
        if seen:assert 0<=int(r['age_ticks'])<int(r['start'])
    shape=(len(SEEDS),len(LAYOUTS),2)
    slots=np.array([r['status'] for r in rows]).reshape(shape)
    errors=np.array([[float(r[k]) if r[k] else 0. for k in HEADER[8:]] for r in rows])
    errors=errors.reshape(*shape,len(METHODS),len(HORIZONS))
    assert np.isfinite(errors).all() and (errors>=0.).all()
    boot=Paired()
    out=[]
    for k in range(2):
        status=slots[:,:,k]
        count={s:int((status==s).sum()) for s in ('seen','unseen','none','ended')}
        assert sum(count.values())==status.size
        seen=status=='seen'
        e=errors[:,:,k]
        alpha=boot.dist(seen)
        assert (alpha>0.).all()
        # Estimate over the seen gates. Each paired resample gets a new
        # denominator: the number of seen gates in that slot, not all starts.
        avg=e[seen].mean(axis=0)
        top=np.percentile(e[seen],90,axis=0)
        ratio={}
        for t in (0,10,16,20):
            ratio[str(t)]={}
            for j,other in enumerate(METHODS[1:],1):
                diff=e[:,:,j,t]-e[:,:,0,t]
                gap=boot.dist(diff)/alpha
                ratio[str(t)][other]=dict(delta=float(diff[seen].mean()),
                    interval=np.percentile(gap,[2.5,97.5]).tolist())
        def by_model(arr):
            return {m:v.tolist() for m,v in zip(METHODS,arr)}
        out.append(dict(slot=k+1,count=count,mean=by_model(avg),p90=by_model(top),reduction=ratio))
    return out

if __name__=='__main__':
    if '--dev' in sys.argv:generate(True)
    elif '--run' in sys.argv:generate()
    else:
        for row in summarize():
            print(row['slot'],row['count'],{k:round(m[20],5) for k,m in row['mean'].items()},
                  row['reduction']['20']['bank'])
