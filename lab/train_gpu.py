"""Supervised motion and depth estimation from causal sighting prefixes.
Also supports a short CPU smoke test. No flight scores enter model selection.
"""
import argparse
from world import *

def train(steps,seed,device):
    assert 0<steps<=9000
    if device=='cuda':
        assert torch.cuda.device_count()==1
        torch.cuda.set_per_process_memory_fraction(.14,0)
        torch.set_float32_matmul_precision('high')
    else:assert steps<=20
    torch.manual_seed(seed)
    events,lab,lens,layout,val=torch.load('observations.pt',weights_only=True,map_location='cpu')
    assert not set(layout[val].tolist())&set(layout[~val].tolist())
    assert len(events)==59868 and val.sum()==7471
    train_idx=torch.where(~val)[0].to(device)
    val_idx=torch.where(val)[0].to(device)
    x,t,d,p,y,n=(z.to(device) for z in (*sequence(events),lab,lens))
    model=GateModel().to(device)
    print(torch.cuda.get_device_name() if device=='cuda' else device,torch.__version__,
          sum(q.numel() for q in model.parameters()),'parameters',flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=device=='cuda')
    grid=.1*torch.arange(21,device=device)
    wg=1+.65*((grid>=.4)&(grid<=1.6)).float()
    wt=wg[None]/wg.sum()
    def loss(idx,train=True):
        # A random prefix per training track. Fixed, disjoint validation courses.
        j=(torch.rand(len(idx),device=device)*n[idx]).long() if train else (n[idx]-1).clamp(max=8)
        h=model.gru(model.encoder(x[idx]))[0][torch.arange(len(idx),device=device),j]
        corr,v,c,w=model.decode(h,d[idx,j])
        aim=p[idx,j]+corr
        theta=(grid*w).unsqueeze(-1)
        pred=(aim[:,1:]-c)[:,None]+theta.cos()*c[:,None]+theta.sin()*(v/w)[:,None]
        vel=theta.cos()*v[:,None]-theta.sin()*(w*c)[:,None]
        base,cc,vv,ww=y[idx].split([3,2,2,1],1)
        angle=((t[idx,j]+grid)*ww).unsqueeze(-1)
        target=(base[:,1:]-cc)[:,None]+angle.cos()*cc[:,None]+angle.sin()*(vv/ww)[:,None]
        velocity=angle.cos()*vv[:,None]-angle.sin()*(ww*cc)[:,None]
        depth=(aim[:,0]-base[:,0]).square()
        e=(pred-target).square().sum(-1)
        dv=(vel-velocity).square().sum(-1)
        # Supervise position over the entire interval, including after a crossing.
        # The depth of a gate is constant in this simulator.
        obj=((e+.035*dv)*wt).sum(1)+.5*(e[:,0]+.055*dv[:,0])+depth
        # Reporting metrics are not losses. In particular, sqrt'(0) is infinite.
        e,depth=e.detach(),depth.detach()
        return torch.stack([obj,(e+depth[:,None]).sqrt().mean(1),depth.sqrt(),
                            (e[:,16]+depth).sqrt(),(e[:,20]+depth).sqrt()],dim=1)
    tic=time.monotonic();best=float('inf')
    short=steps<101
    prefix=('pilot' if short else 'gate')+f'-{H}-{seed}'
    with open(prefix+'.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['step','train','val','mae_m','mae_depth_m','h16_m','h20_m','seconds','peak_MiB'])
        for i in range(1,steps+1):
            opt.param_groups[0]['lr']=min(1.,i/100)*(.000055+.00078*(1.+np.cos(np.pi*i/steps)))
            selected=train_idx[torch.randint(len(train_idx),(512,),device=device)]
            loss_vec=loss(selected)
            obj=loss_vec[:,0].mean()
            opt.zero_grad(set_to_none=True);obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            if i in (1,10,steps) or i%250==0:
                with torch.no_grad():
                    score=torch.cat([loss(idx,False) for idx in val_idx.split(1024)],0).mean(0).tolist()
                row=[i,obj.item(),*score,time.monotonic()-tic,
                    torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else 0.]
                assert np.isfinite(row).all()
                wr.writerow(row);f.flush();print(*[round(k,6) for k in row],flush=True)
                if row[2]<best:
                    torch.save({k:p.cpu() for k,p in model.state_dict().items()},prefix+'.pt')
                    best=row[2]
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=8000)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args()
    train(args.steps,args.seed,args.device)
