"""A controlled policy improvement step from action-level comparisons."""
from pathlib import Path
from datetime import datetime,timezone
import torch
from torch.nn import functional as F
import numpy as np
import csv,math,time,json
from refit.validation import policy
from refit.recovery import estimator
from refit.locks import h,verify
from branches.sim import Branch,branch_path
from .layout import check,CONDITIONS,LEARN,STOP
from .branch import collect,Pair,join
from .command import Advantage,EVERY

HOME=Path('tempo')
STEPS=1600
BATCH=256

def lock(seed):
    path=HOME/'development'/str(seed)
    assert seed==62 and not path.exists()
    check()
    doc=verify('search')
    files=[*HOME.glob('*.py'),HOME/'DESIGN.md',Path('refit/search.json')]
    deps={p.as_posix():h(p) for p in sorted(files)}
    path.mkdir(parents=True)
    with (path/'start.json').open('x') as f:
        json.dump(dict(seed=seed,sha=deps,utc=datetime.now(timezone.utc).isoformat(),
            fork=h(branch_path()),score=doc['simulator'],fit=LEARN,stop=STOP),f,indent=1)
    return path

def verify_code(path):
    doc=json.loads((path/'start.json').read_text())
    assert doc['fork']==h(branch_path())
    for p,d in doc['sha'].items():assert h(p)==d,p

def record(seed,path,begin):
    spec=policy('joint','guarded')
    rng=np.random.default_rng(1137621+seed)
    init,net=estimator(spec,seed)
    sim=Branch()
    series=[]
    table=[]
    try:
        for part,group in [('train',LEARN),('stop',STOP)]:
            batches=[]
            for i,b in enumerate(group):
                # A balanced set of time offsets for each full group of 8 blocks.
                offset=((i*5)+seed)%EVERY
                v,g=CONDITIONS[i%len(CONDITIONS)] if part=='train' else ((2.,16),(2.,20),(1.5,16),(2.,10))[i]
                tick=time.perf_counter()
                out,final,info=collect(sim,init,net,b,v,g,spec,rng,offset)
                data=dict(part=part,base=b,speed=v,gap=g,offset=offset,**info,
                    finished=int((final.meta[:,1]==1).sum()),
                    changed=int((out.move.abs()>1.e-5).sum()),
                    flips=int((out.target[:,2]!=0.).sum()),seconds=time.perf_counter()-tick)
                table.append(data)
                batches.append(out)
                print(part,i+1,len(out.obs),data['flips'],round(time.perf_counter()-begin,2),flush=True)
            rows=join(batches)
            torch.save(rows._asdict(),path/(part+'.pt'))
            series.append(rows)
    finally:sim.close()
    with (path/'collect.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return series

def huber(x,y):
    return F.huber_loss(x,y,delta=.15)/(.05**2)

def chosen(output,index):
    return output.gather(1,index[:,None]).squeeze(1)

@torch.no_grad()
def diagnostics(net,train,valid):
    y=valid.target[:,0]
    z=chosen(net(valid.obs),valid.plus)
    means=torch.stack([train.target[train.plus==k,0].mean() for k in (0,1)])
    keep=y.abs()>.005
    def scores(proposal):
        return dict(absoluteMs=float(1.e3*(proposal-y).abs().mean()),loss=float(huber(proposal,y)),
                    correct=int((proposal[keep]*y[keep]>0).sum()))
    return dict(count=len(y),nontrivial=int(keep.sum()),meanBySignMs=(1000*means).tolist(),
                zero=scores(torch.zeros_like(y)),constant=scores(means[valid.plus]),learned=scores(z))

def train(seed,path,learn,stop):
    torch.manual_seed(534765+seed)
    value=Advantage()
    checkpoint=path/'selected.pt'
    assert not checkpoint.exists()
    best=float('inf')
    opt=torch.optim.AdamW(value.parameters(),lr=.0015,weight_decay=.025)
    with (path/'loss.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','train','validation'])
        for j in range(1,STEPS+1):
            opt.param_groups[0]['lr']=.0015*min(1.,j/80.)*(.12+.88*math.cos(math.pi*j*.5/STEPS)**2)
            i=torch.randint(len(learn.obs),(BATCH,))
            z=chosen(value(learn.obs[i]),learn.plus[i])
            cost=huber(z,learn.target[i,0])
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if j%100:continue
            info=diagnostics(value,learn,stop)
            v=info['learned']['loss']
            w.writerow([j,float(cost.detach()),v])
            if v<best:
                best=v
                index=j
                torch.save(value.state_dict(),checkpoint)
    value.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
    stats=diagnostics(value,learn,stop)
    assert stats['learned']['loss']==best
    stats.update(selected=index,train=len(learn.obs),params=sum(p.numel() for p in value.parameters()))
    return stats

def run(seed=62):
    torch.set_num_threads(1)
    start=time.perf_counter()
    path=lock(seed)
    data=record(seed,path,start)
    stats=train(seed,path,*data)
    stats['seconds']=time.perf_counter()-start
    verify_code(path)
    print(stats,flush=True)
    stats['sha']={p.name:h(p) for p in sorted(path.iterdir()) if p.is_file()}
    with (path/'record.json').open('x') as f:json.dump(stats,f,indent=1,allow_nan=False)

if __name__=='__main__':run()
