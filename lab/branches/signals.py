"""Out-of-sample tests of the fitted cost slope, separate from race ranking.

Test a prespecified last-iterate critic at its own last policy. Each row is
one actual intervention on a pair of continuations from a nominal visit.
The sign of the perturbation is random. Commands after the pulse are closed
loop, so after one step the future observations and commands may differ.
"""
from pathlib import Path
import csv,json,time
import numpy as np
import torch
from bounded.lock import verify,freeze,sha
from bounded.split import previously_used,ids,TRAIN,DEV,SELECT,FINAL
from .courses import PILOT,COLLECT,CHOOSE
from .lineage import fetch
from .train_data import reset_state,measure,step
from .warm import DIR,SEEDS
from .sim import Branch
from .paired import Observation,branch,collect,LENGTH,PERIOD
from .objective import Slope,directional
from .student import innovation
from feedback import hits
from pilot import C,N,physics

HELD=tuple(215111177+2000000*i for i in range(4))
PREFIX=DIR/'held'
DELTA=.5
CONDITION=(2.,16)
LABELS=['cost','estimate','axial','delta_x','delta_y','delta_z','failure_difference','near_difference',
        'plus_time','plus_y','plus_z','plus_radius','plus_margin','minus_time','minus_y','minus_z',
        'minus_radius','minus_margin']
def check():
    used=previously_used()|ids((*TRAIN,*DEV,*SELECT,*FINAL,*PILOT,*COLLECT,*CHOOSE))
    assert len(ids(HELD))==512 and ids(HELD).isdisjoint(used)
    print('Separate cost test',len(ids(HELD)),'unused courses.')

def args(seed,j):
    return dict(rng=np.random.default_rng(3117441+seed*31+j),offset=(5*j+seed)%PERIOD,pulse=DELTA)

@torch.no_grad()
def probe(sim,w,net,value,b,v,q,*,rng,offset,pulse):
    sim.lib.set_gate_speed(C.c_double(v))
    state=reset_state(sim,b,q)
    bias=state.previous.clone()
    predicted=None
    records=[]
    extra=0
    for t in range(200):
        x=measure(sim,w,state)
        bias=innovation(bias,x.state,predicted)
        a,base,z=net.sample(x,bias)
        if t%PERIOD==offset and t+LENGTH<=200:
            lanes=np.flatnonzero(sim.meta[:,1]==0)
            which=x.passed.numpy()[lanes]
            eps=torch.from_numpy(rng.normal(size=(N,3)).astype('f'))
            right=net.output(x.state,a+pulse*eps)
            left=net.output(x.state,a-pulse*eps)
            sim.save()
            pos,npair=branch(sim,w,net,x,right,bias,t,progress=True)
            P=hits(sim)[lanes,which].copy()
            neg,nopp=branch(sim,w,net,x,left,bias,t,progress=True)
            M=hits(sim)[lanes,which].copy()
            extra+=npair+nopp
            sim.restore()
            dy=torch.tensor(pos[:,3]-neg[:,3],dtype=torch.float32)
            d=Observation(x.state,x.gates,x.count,x.passed,x.previous,bias,base,z,a,right-left,dy).select(lanes)
            predicted_cost=directional(value(d),d).numpy()
            axial=-.38*.6*.75*d.delta[:,0].numpy()
            change=(pos-neg)[lanes,:2]
            assert np.isfinite(predicted_cost).all()
            assert (P[:,0]>=0.).all() and (M[:,0]>=0.).all()
            tick=np.full(len(lanes),t)
            records.append(np.column_stack((tick,lanes,which+1,d.target.numpy(),predicted_cost,axial,
                           d.delta.numpy(),change,P,M)))
        predicted=physics(x.state,a,sim.lib)
        state=step(sim,x,a)
        if sim.meta[:,1].all():break
    rows=np.concatenate(records)
    assert rows.shape[1]==len(LABELS)+3 and np.isfinite(rows).all()
    return rows,sim.meta.copy(),extra

def network(seed):
    w,net=fetch('joint',seed,'16x100')
    f=DIR/'trained'/f'imitate-joint-{seed}'/'slope.pt'
    value=Slope()
    value.load_state_dict(torch.load(f,weights_only=True))
    return w,net,value.requires_grad_(False).eval()

def test():
    check()
    sim=Branch()
    w,net,model=network(62)
    b=PILOT[-1]
    options=(sim,w,net,b,*CONDITION)
    data,truth,count=collect(*options,**args(62,0),progress=True,check=True)
    rows,result,cost=probe(sim,w,net,model,b,*CONDITION,**args(62,0))
    np.testing.assert_array_equal(truth,result)
    np.testing.assert_array_equal(data.delta.numpy(),rows[:,6:9])
    np.testing.assert_array_equal(data.target.numpy(),rows[:,3])
    assert count['pairs']==len(rows) and count['extra']==cost
    assert count['flips']==int(np.abs(rows[:,9]).sum())
    print('Reproduced',len(rows),'paired costs and action differences.')
    sim.close()

def evaluate():
    verify('signals')
    torch.set_num_threads(1)
    sim=Branch()
    PREFIX.mkdir(exist_ok=True)
    for seed in SEEDS:
        path=PREFIX/f'joint-{seed}.csv'
        tmp=path.with_suffix('.tmp')
        marker=path.with_suffix('.json')
        if path.exists() and marker.exists():
            assert sha(path)==json.loads(marker.read_text())['digest']
            continue
        start=time.perf_counter()
        w,net,value=network(seed)
        record=[]
        with tmp.open('x',newline='') as f:
            out=csv.writer(f)
            out.writerow(['seed','course','tick','gate',*LABELS])
            for j,b in enumerate(HELD):
                rows,meta,extra=probe(sim,w,net,value,b,*CONDITION,**args(seed,j))
                decisions=int(np.ceil(meta[:,3]*10.-1.e-4).sum())
                for row in rows:
                    t,i,k=map(int,row[:3])
                    out.writerow([seed,b+7211*i,t,k,*[format(a,'.10g') for a in row[3:]]])
                record.append(dict(base=b,pairs=len(rows),extra=extra,decisions=decisions))
                f.flush()
        tmp.rename(path)
        runs=dict(seed=seed,digest=sha(path),elapsed=time.perf_counter()-start,logs=record)
        marker.write_text(json.dumps(runs,indent=1)+'\n')
        print(seed,round(runs['elapsed'],2),flush=True)
    sim.close()
    verify('signals')

def commit():
    check()
    files=[]
    for label in ('actors','warm','m_updates'):
        files.extend(verify(label)['sha256'])
        files.append(f'bounded/{label}.json')
    files.extend(['branches/signals.py','branches/signal_report.py','branches/lineage.py','branches/SIGNALS.md'])
    freeze('signals',files)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','lock','test','run'])
    a=p.parse_args()
    torch.set_num_threads(1)
    {'check':check,'lock':commit,'test':test,'run':evaluate}[a.action]()
