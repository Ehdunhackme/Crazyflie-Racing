"""Capture a paired replay after selection. Recording has no path to actions.

Choose the lower median finish time of the registered main policy. All other
methods use that exact layout, outage, initial state and policy seed. Verify
every result against the separately saved score sheet before rendering.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from pilot import C,Fleet,N
from .lock import sha
from .metrics import RACES,DIR
from .split import SEEDS,FINAL,PRIMARY,starts
from .baselines import OTHERS,build
from .race import check_manifest

DEST=DIR/'demo'
LABELS={
 'joint':'Paired RL','motion':'BPTT student','policy':'PPO student','path':'Path only',
 'event':'Paired cost only','clip':'Same start, PPO','warm':'Imitation','small':'Compact + climb limit',
 'warmmotion':'BPTT imitation','warmpolicy':'PPO imitation',
 'smallmotion':'BPTT compact + climb limit','smallpolicy':'PPO compact + climb limit',
 'mpc':'MPC','reliable':'MPC, slower','jointactor':'Joint actor','ppoactor':'PPO',
 'bpttactor':'BPTT','dreamer':'DreamerV3','previous':'Original planner','uncapped':'No climb limit',
 'previousppo':'PPO + plan','previousbptt':'BPTT + plan','boxjoint':'Joint + bounded plan',
 'boxmotion':'BPTT + bounded plan','boxppo':'PPO + bounded plan','unbounded':'No command box',
 'previewwarm':'Imitation + preview','previewjoint':'Paired RL + preview','previewmotion':'BPTT student + preview',
 'previewpolicy':'PPO student + preview','previewpath':'Path + preview',
 'previewevent':'Paired cost + preview','previewclip':'Same start, PPO + preview'
}

def choose():
    lock=json.loads((DIR/'confirmation.json').read_text())
    main=lock['main']
    selected=lock['film']
    assert selected[0]==main and set(selected)<=set(LABELS)
    rows={}
    for method in selected:
        rows[method]={}
        for seed in SEEDS:
            path=RACES/f'{method}-{seed}.csv'
            assert sha(path)==json.loads(path.with_suffix('.json').read_text())['digest']
            with path.open(newline='') as f:
                for r in csv.DictReader(f):
                    if (float(r['speed']),int(r['gap']))!=PRIMARY:continue
                    assert r['mode']==method and int(r['seed'])==seed
                    key=(int(r['course']),seed)
                    assert key not in rows[method]
                    rows[method][key]=r
        assert len(rows[method])==len(FINAL)*128*len(SEEDS)
    pool=sorted((float(r['time']),*key) for key,r in rows[main].items() if r['result']=='1')
    which=(len(pool)-1)//2
    t,course,seed=pool[which]
    batch,= [b for b in FINAL if 0<=course-b<=7211*127 and not (course-b)%7211]
    lane=(course-batch)//7211
    cut=int(starts(batch)[lane])
    records={m:rows[m][course,seed] for m in selected}
    assert all(int(x['start'])==cut for x in records.values())
    out=dict(course=course,base=batch,lane=lane,seed=seed,speed=PRIMARY[0],gap=PRIMARY[1],start=cut,
             primary=main,rank=which+1,candidates=len(pool),records=records)
    with (DIR/'example.json').open('x') as f:json.dump(out,f,indent=1)
    print('Example',main,t,which+1,len(pool))
    return out

def encode(im):
    idx=np.flatnonzero(np.diff(im.reshape(-1)))+1
    return (np.diff(np.r_[0,idx,im.size])*10+im.flatten()[np.r_[0,idx]]).tolist()

class Trace:
    def __init__(self,sim,lane):
        self.sim=sim
        self.index=lane
        self.log=[]
        self.img=[]
        self.actions=[]
        self.done=False
    def __getattr__(self,name):return getattr(self.sim,name)
    def advance(self,act,*args,**kw):
        if not self.done:
            row=self.sim.record(self.index)
            frame=self.sim.photo(self.index)[0]
            self.log.append(row.copy())
            self.img.append(encode(frame))
            self.actions.append(act[self.index].tolist())
        v=self.sim.advance(act,*args,**kw)
        if not self.done and self.sim.meta[self.index,1]:
            self.log.append(self.sim.record(self.index).copy())
            self.done=True
        return v

def setup(method,seed,cpu=False):
    if method in OTHERS:return build(method,seed,cpu)
    from .decide import controller
    return controller(method,seed)

def record(sim,pilot,method,b,lane,seed,v,gap):
    tape=Trace(sim,lane)
    cut=int(starts(b)[lane])
    course=b+lane*7211
    storage=np.zeros((4000,49),np.float64)
    sim.lib.trace_lane(lane)
    sim.lib.trace_on(C.c_void_p(storage.ctypes.data))
    try:
        m=pilot(tape,b,v,gap)
        n=sim.lib.trace_count()
    finally:sim.lib.trace_on(None)
    assert tape.done and n==round(float(m[lane,3])*200.)
    assert all(v==[112*84*10] for v in tape.img[cut:cut+gap])
    hit=np.zeros((8,5),np.float64)
    sim.lib.crossings(lane,C.c_void_p(hit.ctypes.data))
    motion=np.vstack([tape.log[0],storage[:n]])
    passed=hit[(hit[:,0]>0)&(hit[:,4]>=0),0]
    motion[:,15]=(motion[:,0,None]>=passed).sum(1)
    motion[-1,16]=m[lane,1]
    assert np.allclose(motion[:,0],np.arange(n+1)*.005,atol=1.e-7)
    assert int(motion[-1,15])==int(m[lane,2])
    assert len(tape.actions)==(n+19)//20
    assert np.isfinite(motion).all() and np.abs(tape.actions).max()<=1.+1.e-6
    return dict(controller=method,label=LABELS[method],seed=course,policy=seed,speed=v,start=cut,span=gap,
       motion=motion.round(7).tolist(),rows=np.array(tape.log).round(7).tolist(),images=tape.img,
       crossings=hit.round(7).tolist(),commands=np.round(tape.actions,7).tolist())

def confirm(clip,r):
    last=clip['motion'][-1]
    assert clip['controller']==r['mode'] and int(r['course'])==clip['seed']
    assert int(r['seed'])==clip['policy'] and int(r['start'])==clip['start']
    assert int(r['gap'])==clip['span'] and float(r['speed'])==clip['speed']
    assert int(last[16])==int(r['result']) and int(last[15])==int(r['gates'])
    assert abs(last[0]-float(r['time']))<.000001 and abs(last[1]-float(r['x']))<.000002
    if r['miss_margin']:assert abs(clip['crossings'][int(last[15])][4]-float(r['miss_margin']))<.000002

def film(jax=False,cpu=False):
    item=json.loads((DIR/'example.json').read_text())
    DEST.mkdir(exist_ok=True)
    sim=Fleet()
    for mode,r in item['records'].items():
        if (mode=='dreamer')!=jax:continue
        target=DEST/f'{mode}.json'
        t=time.perf_counter()
        check_manifest(mode,item['seed'])
        if target.exists():
            confirm(json.loads(target.read_text()),r)
            continue
        fn=setup(mode,item['seed'],cpu)
        clip=record(sim,fn,mode,item['base'],item['lane'],item['seed'],item['speed'],item['gap'])
        confirm(clip,r)
        with target.open('x') as f:json.dump(clip,f,separators=(',',':'),allow_nan=False)
        print(mode,clip['motion'][-1][0],round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--choose',action='store_true')
    p.add_argument('--dreamer',action='store_true')
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.choose:choose()
    else:film(args.dreamer,args.cpu)
