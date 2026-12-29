"""Development only. What margin and time does another lookahead buy?"""
import argparse,csv,time
import numpy as np,torch
from dataclasses import replace
from .lookahead import Preview,race
from .test_lookahead import load_pilot
from .warm import SCREENS,DIR
from feedback import hits
from fleet import Fleet
from pilot import load_world,weights
from bounded.development import score,COLS

CAREFUL=Preview()
CENTER=replace(CAREFUL,radius=0.,brake=.55)
FAST=replace(CENTER,boost=.12,speed=4.8)
PREVIEWS={'one':None,'tight':CAREFUL,'center':CENTER,'fast':FAST,
          'common':replace(FAST,horizon=17,authority='common'),
          'separate':replace(FAST,horizon=17,authority='separate'),
          'lens':replace(FAST,lens=True),
          'both':replace(FAST,lens=True,horizon=17,authority='common'),
          'limited':replace(CENTER,horizon=10),'long':replace(FAST,horizon=17),
          'agile':replace(CAREFUL,gamma=1.22,forward=.40,brake=.66),
          'mild':replace(CAREFUL,gamma=.72,forward=.4,radius=.04,brake=.5),
          'local':replace(FAST,linearize=.22),'all':replace(FAST,linearize=0.),
          'filter':replace(CAREFUL,radius=.025,boost=.07,speed=4.8,linearize=.18),
          'assist':replace(CAREFUL,radius=.025,boost=.07,speed=4.8)}
AUX='changed changed05 meanDelta jerk driveLimit sideLimit maxDelta both'.split()

def observe(sim,w,net,base,speed,gap,cfg):
    logs=[]
    def log(t,x,a,bias,tape,d):
        u=tape.u[:,0]
        live=sim.meta[:,1]==0
        ref=a-x.previous
        mag=(a-u).norm(dim=1)
        logs.append(torch.stack([(mag>1.e-5).float(),(mag>.05).float(),mag,ref.square().sum(1),
            (a[:,0].abs()>.99).float(),(a[:,1].abs()>.99).float(),mag,(tape.t[:,1]>0).float()],1)[live].numpy())
    if cfg is None:
        def single(t,x,a,ref,z,bias):
            live=sim.meta[:,1]==0
            diff=a-x.previous
            zero=a[:,0]*0.
            logs.append(torch.stack([zero,zero,zero,diff.square().sum(1),
                 (a[:,0].abs()>.99).float(),(a[:,1].abs()>.99).float(),zero,zero],1)[live].numpy())
        m=net.race(sim,w,base,speed,gap,single)
    else:
        m=race(sim,w,net,base,speed,gap,cfg,log)
    a=np.concatenate(logs,axis=0)
    out=score(m,hits(sim))
    assert len(a)==out[5]
    extra=a.sum(axis=0,dtype='f8')
    extra[6]=a[:,6].max()
    extra[2:4]/=len(a)
    return [*out,*extra]

def pilot(names,step,label,count):
    torch.set_num_threads(1)
    dest=DIR/'pilot'/f'preview-{label}-{step}.csv'
    begin=time.perf_counter()
    w=load_world(weights(62))
    net=load_pilot(step)
    sim=Fleet()
    with dest.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['name','step','base','speed','gap',*COLS,*AUX,'wall'])
        for name in names:
            allruns=[]
            for b,v,q in SCREENS[:count]:
                row=observe(sim,w,net,b,v,q,PREVIEWS[name])
                writer.writerow([name,step,b,v,q,*row,time.perf_counter()-begin])
                f.flush()
                allruns.append(row)
            z=np.sum(allruns,axis=0)
            print(name,z[1:3],round(z[6]/z[1],5),z[10:13],round(z[14]/z[5],3),round(time.perf_counter()-begin,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--modes',nargs='+',choices=PREVIEWS,default=['one','tight','center','fast'])
    p.add_argument('--count',type=int,choices=range(1,6),default=2)
    p.add_argument('--step',type=int,default=4)
    args=p.parse_args()
    assert args.name.isalnum()
    pilot(args.modes,args.step,args.name,args.count)
