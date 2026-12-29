"""Small regression on an immutable decoder and immutable observations."""
import argparse
import csv
import math
from pathlib import Path
import time
import torch

from crossgate.fit import discrepancy,evaluate
from .screen import ROOT,COLUMNS,parts
from .gain import Gain

@torch.no_grad()
def collect(seed):
    keys=('quality','shared','geom','true','n','valid','course')
    data={}
    n=0
    total=59868*5-7471
    for block in parts(seed,only_valid=False,quality=True):
        if not data:
            data={k:torch.empty((total,*block[k].shape[1:]),dtype=block[k].dtype) for k in keys}
        end=n+len(block['n'])
        for k in keys:data[k][n:end]=block[k]
        n=end
    assert n==total and torch.isfinite(data['quality']).all() and data['quality'].shape==(total,42)
    assert data['valid'].sum()==29884
    return data

def objective(yhat,truth):
    xyz,arrival,dv=discrepancy(yhat,truth)
    # Include the same horizon grid as the decoder. The root terms
    # give smaller errors a visible gradient alongside mean square.
    dist=(xyz+1e-6).sqrt()
    miss=(arrival+1e-6).sqrt()
    tail=(miss-.32).clamp_min(0.)
    return (.07*(dist+miss)+.4*xyz+.6*arrival+2.*tail.square()+.019*dv).mean()

def fit(seed,series,steps=1600):
    torch.set_num_threads(1)
    torch.manual_seed(seed+8345901)
    path=ROOT/series/str(seed)
    path.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    data=collect(seed)
    split=data['valid']
    train,=torch.where(~split)
    valid,=torch.where(split)
    assert not set(data['course'][train].tolist())&set(data['course'][valid].tolist())
    net=Gain()
    print(seed,'prepared',len(train),len(valid),sum(p.numel() for p in net.parameters()),round(time.perf_counter()-start,2),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    def pred(idx):
        return net(data['shared'][idx],data['geom'][idx],data['quality'][idx])
    best=math.inf
    with (path/'curve.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','loss','validation','seconds'])
        for j in range(1,steps+1):
            opt.param_groups[0]['lr']=.004*min(1.,j/50.)*(.15+.85*math.cos(.5*math.pi*j/steps)**2)
            idx=train[torch.randint(len(train),(512,))]
            opt.zero_grad(set_to_none=True)
            loss=objective(pred(idx),data['true'][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.2,error_if_nonfinite=True)
            opt.step()
            if j%200==0 or j==steps:
                with torch.no_grad():
                    v=float(objective(pred(valid),data['true'][valid]))
                    if v<best:
                        best=v
                        torch.save(net.state_dict(),path/'model.pt')
                w.writerow((j,float(loss.detach()),v,time.perf_counter()-start))
                f.flush()
    net.load_state_dict(torch.load(path/'model.pt',weights_only=True,map_location='cpu'))
    with torch.no_grad(),(path/'validation.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(COLUMNS)
        shared=data['shared'][valid]
        fixed=torch.where((data['n'][valid]>=6)[:,None],data['geom'][valid],shared)
        for name,g in [('shared',shared),('history',fixed),('learned',pred(valid))]:
            dx=(g[:,0]-data['true'][valid,0]).abs().mean().item()
            for row in evaluate(data,valid,g):
                w.writerow((name,*row,dx,time.perf_counter()-start))
                if row[1]==2. and row[0] in ('all','2','independent'):
                    print(seed,name,row[0],*[round(1000*x,2) for x in (row[3],row[4],dx)],row[6],flush=True)
    print(seed,'elapsed',round(time.perf_counter()-start,2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('series')
    p.add_argument('seeds',nargs='+',type=int,choices=range(62,67))
    p.add_argument('--steps',type=int,default=1600)
    a=p.parse_args()
    if not (a.series.isalnum() and 10<=a.steps<=4000):p.error('expected a label and 10-4000 updates')
    for seed in a.seeds:fit(seed,a.series,a.steps)
