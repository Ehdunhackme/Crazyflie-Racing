"""Continue DAgger from the frozen compact actor on its own visits.

Learn only the feedforward correction. All network inputs can be computed
from the same camera fits, past commands and vehicle state used at test.
"""
import argparse
import csv
import json
import math
import time
import numpy as np
from pathlib import Path
import torch
from .student import Student
from .courses import PILOT,COLLECT,CHOOSE
from feedback import hits
from racer import components
from bounded.planner import Controller,Setting
from fleet import Fleet
from course import SEEDS

DIR=Path('branches')
WARM=10
SCHEDULE=((2.,16),(2.,20),(1.,16),(2.,0),(1.5,16),(2.,16),(2.,20),(2.,16),(1.5,16),(2.,16))
SCREENS=[(b,v,q) for b,(v,q) in zip(PILOT,[(2.,16),(2.,20),(1.,16),(1.5,16),(2.,0)])]
OPTIONS=[(b,v,q) for b,(v,q) in zip(CHOOSE,[(2.,16),(2.,16),(2.,20),(2.,0),(1.,16),(1.5,16)])]

def teacher_for(parent):
    return {'imitate':'refined','imitateppo':'rankppo','imitatemotion':'rankmotion'}[parent]

def scores(arrays):
    m=np.concatenate(arrays)
    ok=m[:,1]==1
    return dict(n=len(m),gates=int(m[:,2].sum()),finish=int(ok.sum()),
                seconds=float(m[ok,3].astype(float).mean()) if ok.any() else 20.,
                total=float(m[ok,3].astype(float).sum()),bounds=int((m[:,1]==2).sum()),
                decisions=int(np.ceil(m[:,3]*10.-1.e-4).sum()))

def validate(sim,w,student,scenarios):
    result=[student.race(sim,w,b,v,gap) for b,v,gap in scenarios]
    return scores(result)

@torch.no_grad()
def targets(sim,w,student,teacher,base,v,span):
    batch=[]
    def label(t,x,act,ref,z,bias):
        idx=sim.meta[:,1]==0
        k=x.passed
        gates=teacher.goal.aim(x.gates,x.history,k,x.state,x.all_counts,base=teacher.geometry)
        cmd=teacher.action(sim.lib,x.state,gates,x.previous,k,bias,x.all_counts)
        # Only student commands are applied. A label cannot change its input.
        batch.append((t,np.where(idx)[0],k.numpy()[idx],
                      torch.cat([ref,z,cmd],1)[idx].clone()))
    m=student.race(sim,w,base,v,span,label)
    h=hits(sim)
    samples=[]
    for t,lanes,idx,points in batch:
        when=h[lanes,idx,0]
        d=h[lanes,idx,4]
        weight=1.+3./(1.+np.exp((d-.2)*25.))*((when>0)&(when-.1*t<=1.2))
        samples.append(torch.cat((points,torch.tensor(weight[:,None],dtype=torch.float32)),1))
    rows=torch.cat(samples).contiguous()
    assert torch.isfinite(rows).all() and rows.shape[1]==81
    assert len(rows)==scores([m])['decisions'],(len(rows),scores([m]))
    return rows,m

def update(student,optimizer,data,j,updates):
    losses=[]
    for i in range(updates):
        b=data[torch.randint(len(data),(384,))]
        # Penalize the unclipped command to keep gradients at saturation.
        actions=b[:,:3]+student.residual(b[:,3:-4])
        target=b[:,-4:-1]
        weight=b[:,-1]
        loss=((actions-target).square().sum(1)*weight).mean()/3
        frac=(j+i/updates)/WARM
        optimizer.param_groups[0]['lr']=.00018+.00052*(1+math.cos(math.pi*frac))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.residual.parameters(),1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return np.mean(losses)

def run(seed,pilot=False,rounds=WARM,parent='imitate',updates=256):
    from arrival import choice
    from variants import MAPPING
    begin=time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(17331+seed)
    out=DIR/('pilot' if pilot else 'warm')/f'{parent}-{seed}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'finished.json').exists():
        print('complete',parent,seed)
        return
    w,a,p=components(teacher_for(parent),seed)
    mode=teacher_for(parent)
    cfg=choice(MAPPING[mode][0]) if mode in MAPPING else choice()
    teacher=Controller(w,a,p,Setting(bounded=False),opts=cfg)
    student=Student(seed,parent)
    sim=Fleet()
    optimizer=torch.optim.AdamW(student.residual.parameters(),lr=.001,eps=1.e-6,weight_decay=.0001,foreach=False)
    history=[]
    if not pilot:assert rounds==WARM and updates==256
    with (out/'train.csv').open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('step,base,speed,gap,n,gates,finish,seconds,total,bounds,decisions,updates,loss,elapsed'.split(','))
        def test(j):
            score=validate(sim,w,student,SCREENS[:2])
            print('dev',seed,j,score['finish'],score['gates'],round(score['seconds'],5),round(time.perf_counter()-begin,2),flush=True)
            with (out/'dev.csv').open('a',newline='') as handle:
                write=csv.writer(handle)
                if not j:write.writerow(['step',*score,'elapsed'])
                write.writerow([j,*score.values(),time.perf_counter()-begin])
        if pilot:test(0)
        for j in range(rounds):
            base=COLLECT[j]
            speed,gap=SCHEDULE[j]
            rows,meta=targets(sim,w,student,teacher,base,speed,gap)
            history.append(rows)
            loss=update(student,optimizer,torch.cat(history),j,updates)
            stats=scores([meta])
            wr.writerow([j+1,base,speed,gap,*stats.values(),updates,loss,time.perf_counter()-begin])
            f.flush()
            if pilot and (not (j+1)%3 or j+1==rounds):test(j+1)
        torch.save(student.residual.state_dict(),out/'residual.pt')
        elapsed=time.perf_counter()-begin
        (out/'finished.json').write_text(json.dumps(dict(parent=parent,seed=seed,steps=rounds,
            updates=rounds*updates,elapsed=elapsed),indent=1)+'\n',encoding='utf8')
        print('finished',parent,seed,round(elapsed,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--steps',type=int,default=WARM)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--parent',choices=['imitate','imitateppo','imitatemotion'],default='imitate')
    args=p.parse_args()
    for seed in args.seeds:run(seed,args.pilot,args.steps,args.parent)
