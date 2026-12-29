"""Train on fixed data only. One CPU thread per process."""
import argparse,csv,math,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .prefixes import prepare,pull
from .observer import advance,CourseReadout

ROOT=Path('crossgate')
GRID=torch.tensor([.0,.3,.6,.9,1.2,1.4,1.6,1.8,2.,2.2,2.5])[None,:,None]
HORIZONS=(0.,.5,1.,1.6,2.,2.5)
MODES=('shared','isolated')
def discrepancy(g,y,grid=GRID):
    pred=advance(g[:,None],grid)
    truth=advance(y[:,None],grid)
    offset=(g[:,0]-y[:,0])[:,None,None]/3.8
    arrival=advance(y[:,None],grid-offset)
    return ((pred[:,:,:3]-truth[:,:,:3]).square().sum(2),
            (pred[:,:,1:3]-arrival[:,:,1:3]).square().sum(2),
            (pred[:,:,3:5]-truth[:,:,3:5]).square().sum(2))

def criterion(fit,y,old):
    xyz,plane,dv=discrepancy(fit,y)
    # The second component makes a large margin error expensive while
    # retaining loss on very close estimates and at the current observation.
    tail=(plane.clamp_min(1.e-9).sqrt()-.32).clamp_min(0.)
    return (.65*xyz+.70*plane+1.2*tail.square()+.020*dv).mean()+(
        .42*xyz[:,0]+.012*dv[:,0]+.001*(fit[:,7]-old[:,7]).square()).mean()

@torch.no_grad()
def predictions(model,data,idx,mask=False):
    if model is None:return data['g'][idx]
    steps=[]
    for sub in idx.split(1024):
        *args,y=pull(data,sub,mask)
        steps.append(model(*args))
    return torch.cat(steps)

@torch.no_grad()
def evaluate(data,idx,pred):
    y=data['true'][idx]
    xyz,plane,_=discrepancy(pred,y,torch.tensor(HORIZONS)[None,:,None])
    course=data['course'][idx]
    n=data['n'][idx]
    block=(course-212000000)//1600000
    # Used for reporting only. No group indicator reaches the model.
    shared=block.remainder(4)>=2
    speed2=block.remainder(8)==7
    for name,which in [('all',n>0),('shared',shared),('independent',~shared),
                       ('2',speed2),('2-few',speed2&(n<6)),('2-mid',speed2&(n>=6)&(n<13)),
                       ('2-many',speed2&(n>=13))]:
        if not which.any():continue
        a=xyz[which].sqrt()
        b=plane[which].sqrt()
        for j,t in enumerate(HORIZONS):
            yield (name,t,len(a),float(a[:,j].mean()),float(b[:,j].mean()),
                   int((b[:,j]>.50).sum()),int((b[:,j]>.595).sum()),
                   float(b[:,j].quantile(.975)),float(a[:,j].square().mean()))

def fit(data,seed,mode,rounds,folder,range_fit):
    torch.manual_seed(seed+6129)
    model=CourseReadout(range_fit=range_fit)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    train,=torch.where(~data['valid'])
    valid,=torch.where(data['valid'])
    assert not set(data['course'][train].tolist())&set(data['course'][valid].tolist())
    print(seed,mode,len(train),len(valid),sum(p.numel() for p in model.parameters()),flush=True)
    out=folder/f'{mode}-{seed}'
    out.mkdir()
    start=time.perf_counter()
    best=math.inf
    with (out/'curve.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('step','loss','validation','seconds'))
        for j in range(1,rounds+1):
            t=j/rounds
            lr=.0015*min(1.,j/90.)*(.12+.88*math.cos(.5*math.pi*t)**2)
            opt.param_groups[0]['lr']=lr
            *x,y=pull(data,train[torch.randint(len(train),(288,))])
            # Matched minibatches in the zero-context control.
            hide=torch.rand(len(y))<.2
            if mode=='isolated':hide.fill_(True)
            x[4][hide]=0.
            opt.zero_grad(set_to_none=True)
            outg=model(*x)
            loss=criterion(outg,y,x[0])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            if j%300==0 or j==rounds:
                pred=predictions(model,data,valid,mode=='isolated')
                val=criterion(pred,data['true'][valid],data['g'][valid]).item()
                if val<best:
                    best=val
                    torch.save(model.state_dict(),out/'weights.pt')
                writer.writerow([j,loss.item(),val,time.perf_counter()-start])
                f.flush()
    model.load_state_dict(torch.load(out/'weights.pt',map_location='cpu',weights_only=True))
    with (out/'validation.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('setting group seconds n xyz plane far outside p975 mse'.split())
        configs=[('original',None,False),(mode,model,mode=='isolated')]
        if mode=='shared':configs.append(('masked',model,True))
        for setting,net,mask in configs:
            pred=predictions(net,data,valid,mask)
            for r in evaluate(data,valid,pred):
                w.writerow([setting,*r])
                if r[0] in ('all','2','independent') and r[1]==2.:
                    print(setting,r[0],r[2],round(r[3]*100,2),round(r[4]*100,2),r[6],flush=True)
    print(mode,seed,'seconds',round(time.perf_counter()-start,3),flush=True)

def run(a):
    torch.set_num_threads(1)
    for seed in a.seeds:
        folder=ROOT/a.output
        folder.mkdir(exist_ok=True)
        assert 1<=a.rounds<=6000 and 62<=seed<=66
        assert all(not (folder/f'{v}-{seed}').exists() for v in a.modes)
        start=time.perf_counter()
        data=prepare(seed,a.chunks)
        prep=time.perf_counter()-start
        print('prepared',seed,round(prep,2),len(data['n']),flush=True)
        with (folder/f'prefix-{seed}.csv').open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(('seed','train','valid','seconds'))
            w.writerow([seed,int((~data['valid']).sum()),int(data['valid'].sum()),prep])
        for mode in a.modes:fit(data,seed,mode,a.rounds,folder,a.range)
        del data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=str)
    p.add_argument('--seeds',type=int,nargs='+',default=[62])
    p.add_argument('--rounds',type=int,default=2100)
    p.add_argument('--chunks',type=int,default=0)
    p.add_argument('--range',action='store_true')
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    a=p.parse_args()
    if not a.output.isalnum():p.error('output should be alphanumeric')
    run(a)
