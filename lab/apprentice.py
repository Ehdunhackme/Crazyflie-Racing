"""Distill each feedback controller into its own 680-input residual actor.

Collect labels before applying the mixed control. The student sees the same
features as the standalone policies. Its runtime never calls the planner.
"""
from pathlib import Path
from dataclasses import replace
import argparse,csv,json,time,math,copy
import torch
import numpy as np
from racer import components,geometry,partial,control,Arrival,choice,MAPPING
from pilot import Fleet,D,N,fly,load_actor,feature,pair,C
from course import SEEDS,BASES,starts,emit,CONDITIONS,HEADER
from variants import RANKED,STUDENTS as NAMES
ROUNDS=12
UPDATES=288
EVAL=(2,4,6,8,10,12)
# Each arm uses exactly the same sequence of course IDs and outage draws.
def batches(seed):
    base=1700000000+(seed-62)*26000000
    return [(base+2000000*i,v) for i,v in enumerate((2.,0.,2.,1.5,2.,1.,2.,0.,1.5,2.,1.,2.))]
CHECKS=((1840000000,2.,16),(1842000000,2.,16),(1844000000,2.,20),(1846000000,0.,16))
def folder(name,seed):
    return Path('distilled')/f'{name}-{seed}'
def teacher(name,seed,smoke=False):
    if smoke:
        from trial import CANDIDATES
        mode='refined';cfg=CANDIDATES['tabrapid']
    else:
        mode=dict(zip(NAMES,('refined',*RANKED.values())))[name]
        cfg=choice(MAPPING[mode][0]) if mode in MAPPING else choice()
    return mode,*components(mode,seed),cfg

class Query(Arrival):
    def aim(self,g,h,k,s,counts,base=None):
        # Pilot.feature consumes the raw causal forecast, including only the
        # current and following gate. No fitted gains, true labels or oracle clock.
        self.raw=g
        return super().aim(g,h,k,s,counts,base)

@torch.no_grad()
def gather(sim,role,student,base,v,span,beta,keep=True):
    mode,w,a,p,cfg=role
    q=Query(w.controller_seed,cfg)
    sim.lib.set_gate_speed(C.c_double(v))
    dataset=[]
    def label(t,s,g,u,k,live,act):
        if not live.any() or t==200:return
        state=feature(q.raw,s,u)
        if keep:
            # Copy labels before changing the command that advances MuJoCo.
            dataset.append(torch.cat([state[live],act[live]],-1).half())
        if beta>0:
            action=student(state).clamp(-1,1)
            if beta==1:act.copy_(action)
            else:act.lerp_(action,beta)
    result,_=control(sim,w,a,base,.12,starts(base),span,p,mode=mode,governor=q,
        geometry=partial(q.aim,base=partial(geometry,blend=1.)),
        pace=q.pace,objective=q.preferred,reserve_turn=q.limit_turn,callback=label)
    if not keep:return result,None
    labels=torch.cat(dataset)
    assert labels.shape[1]==D+3 and torch.isfinite(labels).all()
    return result,labels

@torch.no_grad()
def evaluate(sim,w,student,tests=CHECKS):
    rows=[]
    for base,v,span in tests:
        sim.lib.set_gate_speed(C.c_double(v))
        out,_=fly(sim,w,student,base,.12,starts(base),np.full(N,span))
        rows.append(out)
    x=np.concatenate(rows)
    ok=x[:,1]==1
    return dict(gates=int(x[:,2].sum()),finished=int(ok.sum()),seconds=float(x[ok,3].mean()) if ok.any() else 20.,
        primary_gates=int(x[:2*N,2].sum()),primary_finished=int(ok[:2*N].sum()))
def rank(q):
    return int(q['primary_gates']),int(q['primary_finished']),int(q['gates']),int(q['finished']),-float(q['seconds'])

def train(name,seed,smoke=False):
    assert not Path('frozen.json').exists()
    dest=Path('apprentice-pilot') if smoke else folder(name,seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        print(name,seed,'complete, kept prior file')
        return
    assert not (dest/'train.csv').exists()
    t0=time.perf_counter()
    torch.manual_seed(seed+810)
    sim=Fleet()
    role=teacher(name,seed,smoke)
    student=copy.deepcopy(role[2]).train()
    assert sum(p.numel() for p in student.parameters() if p.requires_grad)==104076
    rng=np.random.default_rng(seed+90000)
    optimizer=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=.001,
                                 weight_decay=.0001,eps=1.e-6,foreach=False)
    history=[];best=None
    schedule=batches(seed)
    if smoke:schedule=schedule[:6]
    val=CHECKS[:2] if smoke else CHECKS
    with (dest/'train.csv').open('x',newline='') as f:
        log=csv.writer(f)
        log.writerow(['round','base','speed','fraction','decisions','total','updates','loss','gates','finished',
                      'seconds','primary_gates','primary_finished','elapsed'])
        for r,(base,v) in enumerate(schedule,1):
            beta=min(1.,(r-1)/4.)
            spans=rng.choice([0,10,16,20],N,p=[.1,.1,.6,.2])
            _,pack=gather(sim,role,student,base,v,spans,beta)
            history.append(pack)
            sizes=np.cumsum([len(x) for x in history])
            # Use uniform sampling from all decision labels collected so far.
            # Store half-precision examples and perform the update in float32.
            rows=torch.cat(history,0)
            losses=[]
            for j in range(UPDATES):
                x=rows[torch.randint(len(rows),(512,))].float()
                fraction=((r-1)*UPDATES+j)/(len(schedule)*UPDATES)
                optimizer.param_groups[0]['lr']=.00012+.00044*(1+math.cos(math.pi*fraction))
                output=student(x[:,:D])
                diff=output-x[:,D:]
                loss=diff.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(),1.)
                optimizer.step()
                losses.append(float(loss.detach()))
            del rows
            chosen=['']*5
            if r in EVAL:
                student.eval()
                stats=evaluate(sim,role[1],student,val)
                student.train()
                chosen=list(stats.values())
                if best is None or rank(stats)>rank(best):
                    best=dict(round=r,**stats)
                    torch.save(student.state_dict(),dest/'actor.pt')
            elapsed=time.perf_counter()-t0
            log.writerow([r,base,v,beta,len(pack),int(sizes[-1]),r*UPDATES,np.mean(losses),*chosen,elapsed])
            f.flush()
            print(name,seed,'round',r,'samples',int(sizes[-1]),'MSE',round(float(np.mean(losses)),6),'validation',*chosen,'elapsed',round(elapsed,2),flush=True)
    assert best
    meta=dict(name=name,seed=seed,teacher=role[0],smoke=smoke,selected=best,
        parameters=sum(p.numel() for p in student.parameters()),updates=len(schedule)*UPDATES,elapsed=elapsed)
    (dest/'complete.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(name,seed,'complete',best,flush=True)

def race(name,seed):
    from world import load_world,weights
    assert Path('frozen.json').is_file()
    out=Path('scores');out.mkdir(exist_ok=True)
    file=out/f'{name}-{seed}.csv'
    if file.exists():
        assert sum(1 for _ in file.open())==1+N*len(BASES)*len(CONDITIONS)
        return
    # No query, actor from a planner or extra input at test time.
    sim=Fleet();w=load_world(weights(seed))
    student=load_actor(folder(name,seed)/'actor.pt')
    with file.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(HEADER)
        for v,span in CONDITIONS:
            sim.lib.set_gate_speed(C.c_double(v))
            for base in BASES:
                fly(sim,w,student,base,.12,starts(base),np.full(N,span))
                emit(wr,sim,name,seed,base,v,span)
                f.flush()
    file.with_suffix('.tmp').replace(file)
    print(name,seed,'complete',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cmd',choices=['pilot','train','race'])
    parser.add_argument('--methods',nargs='+',choices=NAMES,default=NAMES)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args=parser.parse_args()
    if args.cmd=='pilot':
        train(NAMES[0],62,True)
    else:
        for name in args.methods:
            for seed in args.seeds:
                (train if args.cmd=='train' else race)(name,seed)
