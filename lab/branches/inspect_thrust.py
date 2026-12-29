"""Inspect the saturation hypothesis on previously used pilot blocks only."""
import argparse,csv,time
from pathlib import Path
import numpy as np
import torch
from pilot import load_world,weights,physics
from fleet import Fleet
from feedback import hits
from .student import Student
from .warm import SCREENS,DIR,scores
from .authority import loads,limit,Limit

RULES=dict(free=Limit(),one_step=Limit(check=.395),mild=Limit(.45),servo=Limit(1.),
           tilt=Limit(lean=1.),combined=Limit(.50,.65),strong=Limit(.85,.85))

def run(label,step,names,seed=62,parent='imitate',stage='dense',method='joint'):
    torch.set_num_threads(1)
    sim=Fleet()
    w=load_world(weights(seed))
    p=DIR/'pilot'
    net=Student(seed,parent)
    if step!='student':
        fp=p/(f'{parent}-{seed}/residual.pt' if step=='warm' else f'{stage}-{parent}-{method}-{seed}/policy-{step}.pt')
        net.residual.load_state_dict(torch.load(fp,weights_only=True))
    out=p/f'control-{label}-{step}-{seed}.csv'
    start=time.monotonic()
    details=p/f'control-{label}-{step}-{seed}-events.csv'
    with out.open('x',newline='') as f,details.open('x',newline='') as fh:
        wr=csv.writer(f)
        events=csv.writer(fh)
        events.writerow('rule,step,seed,base,lane,result,gate,x,time,miss,up_min,request_max,tilt_max,pred_tilt_max,changes'.split(','))
        for name in names:
            rule=RULES[name]
            collection=[]
            for b,v,q in SCREENS:
                history=[]
                def apply(j,x,a,ref,z,bias):
                    up,d=loads(x.state,a)
                    highest=.027*(9.81+6.*a[:,2])/(4.*up)+d.amax(1)
                    predicted=physics(x.state,a,sim.lib)[:,4:6].norm(dim=1)
                    proposal=limit(x.state,a,rule,sim.lib)
                    changed=(proposal-a).abs().amax(1)>1.e-6
                    history.append(torch.stack((up,highest,x.state[:,4:6].norm(dim=1),predicted,changed,
                                                torch.tensor(sim.meta[:,1]==0)),1).numpy())
                    a.copy_(proposal)
                m=net.race(sim,w,b,v,q,apply)
                collection.append(m)
                z=np.stack(history)
                h=hits(sim)
                margin=h[:,:,4][h[:,:,0]>0]
                actual=scores([m])
                if name==names[0] and b==SCREENS[0][0]:
                    wr.writerow(['rule','step','seed','base','speed','gap',*actual,'changes','saturated','risk','lt10','lt20','p01','wall'])
                live=z[:,:,5]>.5
                wr.writerow([name,step,seed,b,v,q,*actual.values(),int(z[:,:,4][live].sum()),
                             int((z[:,:,1][live]>.115).sum()),int((z[:,:,3][live]>.395).sum()),
                             int((margin<.10).sum()),int((margin<.20).sum()),np.quantile(margin,.01),time.monotonic()-start])
                f.flush()
                for i in np.where(m[:,1]!=1)[0].tolist():
                    t=m[i,3]
                    r=z[:,i][live[:,i]][-15:]
                    events.writerow([name,step,seed,b,i,int(m[i,1]),int(m[i,2])+1,sim.record(i)[1],t,m[i,5],
                        r[:,0].min(),r[:,1].max(),r[:,2].max(),r[:,3].max(),r[:,4].sum()])
                fh.flush()
            stat=scores(collection)
            print(name,stat['finish'],stat['gates'],round(stat['seconds'],4),round(time.monotonic()-start),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('step')
    p.add_argument('--names',nargs='+',choices=list(RULES),default=list(RULES))
    opts=p.parse_args()
    run(opts.label,opts.step,opts.names)
