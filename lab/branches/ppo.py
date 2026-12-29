"""Clipped policy adaptation using the same single-pass residual architecture.

Four stochastic visits per course give approximately the same number of
executed actions as the nominal trajectory and its two-way simulator forks.
All commands are clipped by the same projection. Compute likelihood ratios
in the unprojected Gaussian, before applying this deterministic map.
"""
import argparse,copy,csv,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pilot import physics,load_world,weights,C,N
from fleet import Fleet
from feedback import hits
from .student import D,innovation
from .smooth import segment
from .authority import Limit
from .train_data import reset_state,measure,step
from .train import DIR,WARM,COLLECT,NROUNDS,PANEL,starting_point,SEEDS,SCREENS,validate,scores

STDEV=.08
REPEATS=4
GAMMA=.99

def credit(crossings,steps):
    # Count each recorded plane only on the step where it was encountered.
    # A power-limited or timed-out flight incurs its terminal penalty below.
    cost=np.zeros((steps,N),np.float32)
    t=crossings[:,:,0]
    lane,k=np.where(t>0)
    stamp=np.ceil(10.*t[lane,k]-1.e-9).astype(int)-1
    assert (stamp>=0).all() and (stamp<steps).all()
    d=crossings[lane,k,4]
    value=.20*(d<.15)+np.clip(.32-d,0.,.45)+2.*np.maximum(.55-d,0.)**2
    np.add.at(cost,(stamp,lane),value)
    assert np.isclose(cost.sum(),value.sum(),rtol=1.e-5)
    return torch.from_numpy(cost)

@torch.no_grad()
def experience(sim,w,student,value,ref,b,v,q,drive,anchor,stdev):
    sim.lib.set_gate_speed(C.c_double(v))
    state=reset_state(sim,b,q)
    bias=state.previous.clone()
    before=None
    hist=[]
    live=torch.ones(N,dtype=torch.bool)
    for t in range(200):
        x=measure(sim,w,state)
        bias=innovation(bias,x.state,before)
        base,z=student.embed(x.state,x.gates,x.count,x.passed,x.previous,bias,x.feature)
        mu=student.residual(z)
        raw=mu+stdev*torch.randn_like(mu)
        u=student.output(x.state,base+raw)
        before=physics(x.state,u,sim.lib)
        state=step(sim,x,u)
        y=sim.dump()[:,:17]
        cost,_=segment(x.state,x.gates,u,x.previous,y,w.step(x.gates),drive)
        code=torch.tensor(sim.meta[:,1]).long()
        alive=code==0
        seconds=(torch.tensor(sim.meta[:,3])-.1*t).clamp(0.,.1)
        progress=.38*(y[:,0]-x.state[:,0]-4.*seconds)
        trust=anchor*(raw-ref(z)).square().sum(1)
        reward=-(cost+trust)*seconds+progress-(code>=2).float()
        hist.append((z,raw,mu,reward,value(z).flatten(),live,alive))
        live=alive
        if not live.any():break
    z,raw,mu,r,v,live,alive=map(torch.stack,zip(*hist))
    r-=credit(hits(sim),len(hist))
    adv=torch.zeros_like(r)
    gain=next_v=torch.zeros(N)
    for j in reversed(range(len(adv))):
        delta=r[j]+GAMMA*alive[j]*next_v-v[j]
        gain=delta+GAMMA*.95*alive[j]*gain
        adv[j]=gain
        next_v=v[j]
    target=(adv+v)[live]
    a=adv[live]
    norm=(a-a.mean())/a.std().clamp_min(1.e-6)
    return (z[live],raw[live],mu[live],norm,target),sim.meta.copy()

def optimize(data,net,actor,value,critic,stdev):
    z,raw,mu,adv,ret=data
    updates=0
    for epoch in range(4):
        for ix in torch.randperm(len(z)).split(512):
            if len(ix)<32:continue
            new=net.residual(z[ix])
            ratio=(((raw[ix]-mu[ix]).square()-(raw[ix]-new).square()).sum(1)/(2.*stdev**2)).exp()
            loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
            mse=F.mse_loss(value(z[ix]).flatten(),ret[ix])
            assert torch.isfinite(loss+mse)
            for opt,seq,obj,norm in [(actor,net.residual,loss,.5),(critic,value,mse,3.)]:
                opt.zero_grad(set_to_none=True)
                obj.backward()
                nn.utils.clip_grad_norm_(seq.parameters(),norm)
                opt.step()
            updates+=1
        with torch.no_grad():
            kl=float((net.residual(z)-mu).square().sum(1).mean()/(2.*stdev**2))
        if kl>.02:break
    return kl,float(mse.detach()),updates

def train(seed,parent='imitate',pilot='',steps=NROUNDS,*,lr=.00005,drive=.55,anchor=3.6,strength=.45):
    torch.set_num_threads(1)
    assert pilot or (steps==NROUNDS and (lr,drive,anchor,strength)==(.00005,.55,3.6,.45))
    t0=time.perf_counter()
    torch.manual_seed(77011+seed)
    name=f'{parent}-ppo-{seed}'
    dest=DIR/('pilot' if pilot else 'trained')/(pilot+'-'+name if pilot else name)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'finished.json').exists():
        print('complete',name)
        return
    w=load_world(weights(seed))
    net=starting_point(seed,bool(pilot),parent)
    net.limit=Limit(strength=strength)
    ref=copy.deepcopy(net.residual).requires_grad_(False)
    value=nn.Sequential(nn.Linear(D,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))
    actor=torch.optim.Adam(net.residual.parameters(),lr=lr,foreach=False)
    critic=torch.optim.Adam(value.parameters(),lr=.0015,foreach=False)
    sim=Fleet()
    with (dest/'log.csv').open('x',newline='') as f:
        wr=csv.writer(f)
        for j in range(steps):
            b=COLLECT[WARM+j]
            v,q=PANEL[j%len(PANEL)]
            rates=lr*(1.-.7*j/NROUNDS)
            actor.param_groups[0]['lr']=rates
            metrics=[]
            visits=[]
            for repeat in range(REPEATS):
                pack,m=experience(sim,w,net,value,ref,b,v,q,drive,anchor,STDEV)
                metrics.append(optimize(pack,net,actor,value,critic,STDEV))
                visits.append(m)
                assert len(pack[0])==scores([m])['decisions']
            kl,mse,batches=np.asarray(metrics).T
            r=scores(visits)
            score={n:'' for n in r}
            if (j+1)%4==0 or j==steps:
                torch.save(net.residual.state_dict(),dest/f'policy-{j+1}.pt')
                if pilot:score=validate(sim,w,net,SCREENS[:2])
                print(name,j+1,score['finish'],score['gates'],score['seconds'],round(kl.mean(),4),round(time.perf_counter()-t0,2),flush=True)
            row=dict(step=j+1,base=b,speed=v,gap=q,repeats=REPEATS,drive=drive,anchor=anchor,strength=strength,
                     lr=rates,**r,kl=kl.mean(),mse=mse.mean(),updates=int(sum(batches)))
            row.update({'dev_'+k:t for k,t in score.items()})
            row['elapsed']=time.perf_counter()-t0
            if not j:wr.writerow(row.keys())
            wr.writerow(row.values())
            f.flush()
    record=dict(seed=seed,parent=parent,mode='ppo',strength=strength,steps=steps,elapsed=time.perf_counter()-t0)
    (dest/'finished.json').write_text(json.dumps(record,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--parent',choices=['imitate','imitateppo'],default='imitate')
    p.add_argument('--pilot',default='')
    p.add_argument('--steps',type=int,default=NROUNDS)
    p.add_argument('--lr',type=float,default=.00005)
    args=p.parse_args()
    assert not args.pilot or args.pilot.isalnum()
    for seed in args.seeds:train(seed,args.parent,args.pilot,args.steps,lr=args.lr)
