"""Counterfactual action training for a fast actor. Separate pilot and selection."""
from pathlib import Path
import argparse,copy,csv,json,time
import numpy as np
import torch
from pilot import load_world,weights
from .warm import DIR,WARM,COLLECT,SCREENS,OPTIONS,scores,validate,SEEDS,Student
from .sim import Branch
from .authority import Limit
from .paired import collect,merge
from .objective import Slope,error,fit,update

NROUNDS=16
PANEL=((2.,16),(2.,20),(1.,16),(2.,0),(2.,16),(1.5,16),(2.,20),(2.,16))
FAMILIES=('joint','path','event')
def starting_point(seed,pilot,parent='imitate'):
    source=DIR/('pilot' if pilot else 'warm')/f'{parent}-{seed}'
    net=Student(seed,parent)
    net.residual.load_state_dict(torch.load(source/'residual.pt',weights_only=True))
    return net

def train(seed,mode,*,pilot='',parent='imitate',steps=NROUNDS,drive=.55,factor=.5,anchor=3.6,pulse=.5,progress=True,strength=.45):
    torch.set_num_threads(1)
    if not pilot:
        assert steps==NROUNDS and progress and (drive,factor,anchor,pulse,strength)==(.55,.5,3.6,.5,.45)
    tic=time.perf_counter()
    torch.manual_seed(77011+seed)
    # Keep the actor sampling and critic sampling sequence matched, including
    # the control arms that drop one term before the optimizer update.
    name=f'{parent}-{mode}-{seed}'
    folder=DIR/('pilot' if pilot else 'trained')/(pilot+'-'+name if pilot else name)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'finished.json').exists():
        print('complete',name)
        return
    sim=Branch()
    w=load_world(weights(seed))
    net=starting_point(seed,bool(pilot),parent)
    net.limit=Limit(strength=strength)
    ref=copy.deepcopy(net.residual).requires_grad_(False)
    actor=torch.optim.Adam(net.residual.parameters(),lr=.000085,foreach=False)
    value=Slope()
    opt=torch.optim.AdamW(value.parameters(),lr=.0008,weight_decay=.005,foreach=False)
    rng=np.random.default_rng(92311+seed)
    history=[]
    if pilot:
        test=SCREENS[:2]
        score=validate(sim,w,net,test)
        print('dev',0,score['finish'],score['gates'],round(score['seconds'],4),flush=True)
    with (folder/'log.csv').open('x',newline='') as stream:
        wr=csv.writer(stream)
        for j in range(steps):
            k=j+1
            v,q=PANEL[j%len(PANEL)]
            b=COLLECT[WARM+j]
            offset=(j*3+j//8)%8
            data,m,count=collect(sim,w,net,b,v,q,rng,offset=offset,pulse=pulse,progress=progress)
            out=scores([m])
            # Predict the paired cost before using this batch for updates.
            pre=error(value,data)
            history.append(data)
            # Retain a short window of recent, near-on-policy action targets.
            history=history[-6:]
            batch=merge(history)
            crit=fit(value,opt,batch,80 if j else 120)
            recent=merge(history[-2:])
            lr=.000085*(1.-.70*j/NROUNDS)
            grads=update(sim,w,net,ref,value,actor,recent,mode=mode,lr=lr,drive=drive,event_factor=factor,anchor=anchor)
            record=dict(step=k,base=b,speed=v,gap=q,offset=offset,pulse=pulse,drive=drive,factor=factor,
                        anchor=anchor,progress=int(progress),strength=strength,lr=lr,**out,**count,**pre,loss=crit,**grads)
            dev={n:'' for n in scores([m])}
            if not k%4 or k==steps:
                torch.save(net.residual.state_dict(),folder/f'policy-{k}.pt')
                if pilot:dev=validate(sim,w,net,test)
                print(name,k,dev['finish'],dev['gates'],round(dev['seconds'],5) if pilot else '-',
                    'weight',round(grads['beta'],2),'wall',round(time.perf_counter()-tic,2),flush=True)
            record.update({'dev_'+key:val for key,val in dev.items()})
            record['elapsed']=time.perf_counter()-tic
            if not j:wr.writerow(record.keys())
            wr.writerow(record.values());stream.flush()
    torch.save(value.state_dict(),folder/'slope.pt')
    sim.close()
    stamp=dict(seed=seed,strength=strength,progress=progress,mode=mode,parent=parent,steps=steps,elapsed=time.perf_counter()-tic)
    (folder/'finished.json').write_text(json.dumps(stamp,indent=1)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',default='')
    p.add_argument('--parent',choices=('imitate','imitateppo','imitatemotion'),default='imitate')
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--modes',nargs='+',choices=FAMILIES,default=('joint',))
    p.add_argument('--steps',type=int,default=NROUNDS)
    p.add_argument('--drive',type=float,default=.55)
    p.add_argument('--factor',type=float,default=.5)
    p.add_argument('--anchor',type=float,default=3.6)
    p.add_argument('--strength',type=float,default=.45)
    p.add_argument('--progress',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--pulse',type=float,default=.5)
    args=p.parse_args()
    assert not args.pilot or args.pilot.isalnum()
    for seed in args.seeds:
        for method in args.modes:
            train(seed,method,pilot=args.pilot,parent=args.parent,steps=args.steps,
                drive=args.drive,factor=args.factor,anchor=args.anchor,pulse=args.pulse,progress=args.progress,strength=args.strength)
