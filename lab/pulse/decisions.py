"""Independent, forced action comparisons on 1,024 development holdouts."""
import csv,json,sys,time
from pathlib import Path
import numpy as np
import torch
from branches.student import innovation
from branches.train_data import measure,step,reset_state
from branches.sim import Branch,branch_path
from pilot import physics,C
from refit.recovery import estimator,act
from refit.validation import policy
from tempo.layout import EVIDENCE,PILOT,PRIMARY,SEEDS
from tempo.branch import other_path
from tempo.command import SIZE,features
from tempo.fly import choose
from .lock import DIR,FAMILIES,verify,h
from .controller import Option,load

DEST=DIR/'decisions'
TIMES=(3,9,15,21,27,33,39,45)
HEADER='actor seed course tick active passed used allow choice qminus qplus less more moveLess moveMore failed failedLess failedMore first second age'.split()

@torch.no_grad()
def sample(sim,base,seed,actor,when):
    v,g=PRIMARY
    spec=policy(actor,'guarded')
    make,net=estimator(spec,seed)
    head=load(Option(actor),seed)
    world=make()
    sim.lib.set_gate_speed(C.c_double(v))
    prev=reset_state(sim,base,g)
    bias=prev.previous.clone()
    prediction=None
    steps=0
    for j in range(when+1):
        x=measure(sim,world,prev)
        bias=innovation(bias,x.state,prediction)
        a,tape,*_=act(sim.lib,world,net,x,bias,spec)
        live=sim.meta[:,1]==0
        if j==when:break
        steps+=int(live.sum())
        prediction=physics(x.state,a,sim.lib)
        prev=step(sim,x,a)
    valid=live&(x.passed.numpy()<6)
    inc=(tape.seen>.5).all(1)&(tape.age[:,0]<=.20001)
    # Log the gate history used by the freshness test, before any continuation.
    first,second=(tape.seen>.5).T.tolist()
    age=tape.age[:,0].tolist()
    predicted=head(features(x,tape,a,bias))
    decision=choose(head,x,tape,a,bias).sign()
    assert not ((decision==1)&(~inc)).any()
    # The branch outcomes never enter the decision above.
    results=[]
    amounts=[]
    for sign in (0,-1,1,0):
        sim.save()
        try:
            alt,cost,travel=other_path(sim,world,net,x,a,bias,when,spec,
                                     (sign*SIZE)*torch.as_tensor(valid))
        finally:sim.restore()
        assert torch.equal(sim.dump()[:,:17],x.state)
        results.append(alt)
        amounts.append(travel)
        steps+=cost
    results[0].identical(results[3],np.ones(sim.n,dtype=bool))
    raw=[f.outcome(when) for f in results[:3]]
    rows=[]
    for i in range(sim.n):
        outcome=[float(z[i,0]-raw[0][i,0]) for z in raw[1:]]
        vals=[int(inc[i]),int(decision[i]),*predicted[i].tolist(),*outcome,
             float(amounts[1][i]),float(amounts[2][i]),*(int(z[i,2]) for z in raw),int(first[i]),int(second[i]),age[i]]
        rows.append([actor,seed,base+7211*i,when,int(live[i]),int(x.passed[i]),int(valid[i]),
                    *(vals if valid[i] else ['']*len(vals))])
        assert len(rows[-1])==len(HEADER)
    return rows,steps

def jobs(args):
    torch.set_num_threads(1)
    dry=args==['--check']
    locked=verify('training' if dry else 'test')
    assert h(branch_path())==verify('training')['branch']
    sim=Branch()
    if dry:
        rows,steps=sample(sim,PILOT[0],62,'joint',27)
        sim.close()
        print('dry run',len(rows),steps,sum(r[6] for r in rows))
        return
    DEST.mkdir(exist_ok=True)
    try:
        for task in args:
            actor,num=task.split('-')
            seed=int(num)
            assert actor in FAMILIES and seed in SEEDS
            path=DEST/(task+'.csv')
            receipt=path.with_suffix('.json')
            if receipt.exists():
                assert h(path)==json.loads(receipt.read_text())['digest']
                continue
            temp=path.with_suffix('.working')
            begin=time.perf_counter()
            steps=0
            with temp.open('x',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(HEADER)
                for b,t in zip(EVIDENCE,TIMES,strict=True):
                    batch,total=sample(sim,b,seed,actor,t)
                    steps+=total
                    writer.writerows(batch)
                    f.flush()
            assert not path.exists()
            temp.rename(path)
            record=dict(start=locked['utc'],digest=h(path),seconds=time.perf_counter()-begin,steps=steps)
            with receipt.open('x') as f:json.dump(record,f,indent=1)
            print(task,steps,round(record['seconds'],2),flush=True)
    finally:sim.close()
    verify('test')

if __name__=='__main__':jobs(sys.argv[1:])
