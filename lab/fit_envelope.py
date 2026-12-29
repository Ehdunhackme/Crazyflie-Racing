"""Train a new confidence decoder without updating the observer or the actor."""
import argparse,csv,time,math,os
from pathlib import Path
from world import GateModel,sequence,torch,np
from confidence_model import Envelope,features,score,HORIZONS,REFERENCE_V,QUANTILES

@torch.no_grad()
def examples(device,seed,demo=False):
    tracks,label,length,layout,valid=torch.load("observations.pt",map_location="cpu",weights_only=True)
    assert len(tracks)==59868 and int(valid.sum())==7471
    assert not set(layout[valid].tolist())&set(layout[~valid].tolist())
    gate=GateModel()
    gate.load_state_dict(torch.load(f'gate-320-{seed}.pt',map_location='cpu',weights_only=True))
    gate=gate.to(device).requires_grad_(False).eval()
    gate.gru.flatten_parameters()
    if demo:
        keep=torch.arange(len(length))<4096
        tracks,label,length,layout,valid=[a[keep] for a in (tracks,label,length,layout,valid)]
    # Four strata of the visible prefix. Short tracks may repeat a sighting.
    rand=torch.Generator().manual_seed(31003)
    uniform=torch.rand((len(length),4),generator=rand)
    frac=(torch.arange(4)[None,:]+torch.where(valid[:,None],.5,uniform))/4
    choice=(frac*length[:,None]).long()
    time=.1*torch.arange(HORIZONS,device=device,dtype=torch.float32)
    xx=[];yy=[]
    for i in range(0,len(label),1024):
        part=slice(i,i+1024)
        e=tracks[part].to(device)
        z,t,d,p=sequence(e)
        j=choice[part].reshape(-1).to(device)
        row=torch.arange(len(e),device=device).repeat_interleave(4)
        h=gate.gru(gate.encoder(z))[0][row,j]
        x=features(h,j+1)
        correction,vel,c,w=gate.decode(h,d[row,j])
        center=p[row,j]+correction
        angle=(w*time)[:,:,None]
        future=(center[:,None,1:]-c[:,None])+c[:,None]*angle.cos()+(vel/w)[:,None]*angle.sin()
        base,cc,vv,ww=label[part].to(device)[row].split([3,2,2,1],1)
        depth=(center[:,:1]-base[:,:1])
        absolute=t[row,j]+time
        target=[]
        # Positive depth error means the true plane is crossed earlier.
        for horizon in (absolute,absolute-depth/REFERENCE_V):
            phase=(ww*horizon)[:,:,None]
            truth=(base[:,None,1:]-cc[:,None])+cc[:,None]*phase.cos()+(vv/ww)[:,None]*phase.sin()
            target.append((future-truth).norm(dim=-1))
        xx.append(x);yy.append(torch.stack(target,1))
    x=torch.cat(xx);y=torch.cat(yy)
    active=valid.repeat_interleave(4).to(device)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    assert x.shape==(len(tracks)*4,322) and y.shape==(len(tracks)*4,2,31)
    return x,y,torch.where(~active)[0],torch.where(active)[0]

def train(seed,steps,device,pilot):
    assert (steps<=32 and pilot) or (device=='cuda' and steps==4096 and not pilot)
    if device=='cuda':
        assert torch.cuda.device_count()==1
        torch.cuda.set_per_process_memory_fraction(.13,0)
        torch.set_float32_matmul_precision('high')
    torch.manual_seed(seed+2000)
    start=time.perf_counter()
    x,y,fit,val=examples(device,seed,demo=pilot)
    model=Envelope().to(device)
    print('pilot' if pilot else 'training',seed,len(fit),len(val),
          sum(p.numel() for p in model.parameters()),torch.__version__,
          torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=device=='cuda')
    @torch.no_grad()
    def validate():
        pred=torch.cat([model(x[ix]) for ix in val.split(1024)])
        label=y[val]
        loss=score(pred,label).mean()
        rates=(pred>=label.unsqueeze(-1)).float().mean((0,2))
        width=pred[:,:,:,1].mean((0,2))
        return [loss.item(),*rates.flatten().tolist(),*width.tolist()]
    best=math.inf
    out=Path(('envelope-pilot-' if pilot else 'envelope-')+str(seed))
    with out.with_suffix('.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['step','train','val','cover50','cover90','cover975','arrival50','arrival90','arrival975','radius90','adjusted90','seconds','peak_MiB'])
        for i in range(1,steps+1):
            opt.param_groups[0]['lr']=min(1.,i/(5 if pilot else 80))*(.000045+.0008*(1.+np.cos(np.pi*i/steps)))
            ix=fit[torch.randint(len(fit),(512,),device=device)]
            pred=model(x[ix])
            loss=score(pred,y[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i in (1,10,steps) or not i%256:
                metrics=validate()
                wall=time.perf_counter()-start
                peak=torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else 0.
                row=[i,loss.item(),*metrics,wall,peak]
                assert np.isfinite(row).all()
                wr.writerow(row);f.flush()
                print(*[round(k,6) for k in row],flush=True)
                if metrics[0]<best:
                    torch.save({k:v.cpu() for k,v in model.state_dict().items()},out.with_suffix('.pt'))
                    best=metrics[0]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True,choices=range(162,167))
    p.add_argument('--steps',type=int,default=4096)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a=p.parse_args()
    train(a.seed,a.steps,a.device,a.pilot)
