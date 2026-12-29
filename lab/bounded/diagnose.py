"""Check close calls on development flights only. No test or validation data."""
import csv,ctypes as C,time
import numpy as np
import torch
from .learn import DIR,FAST,CHECKPOINTS,METHODS,Controller,Fleet,components,coefficients,score,KEYS,COLS,params
from .split import DEV,SEEDS,GRID,starts
from feedback import hits

def experiments():
    # Use fixed, matched subsets for model development. Each seed gets
    # one primary batch and one high-speed batch with a 2 second gap.
    for j,seed in enumerate(SEEDS):
        for b,v,q in ((DEV[j],2.,16),(DEV[(j+1)%5],2.,20)):
            yield seed,b,v,q

def run(sim,mode,policy,base,speed,gap,seed,name,detail):
    history=[]
    def record(t,s,g,k,live,u):
        assert torch.isfinite(u).all()
        assert u.abs().max()<=1+1.e-6
        history.append(torch.stack([k.float(),s[:,7],u[:,0],u[:,1],u[:,2],g[:,0,-1],
                                    g[:,0,0]-s[:,0],g[:,0,-2],live.float()],1).numpy())
    sim.lib.set_gate_speed(C.c_double(speed))
    m=policy.race(sim,base,starts(base),np.full(128,gap),record)
    assert (m[:,1]>0).all()
    rec=np.stack(history)
    h=hits(sim)
    for i in range(128):
        lane=rec[:,i]
        for gate,(t,dy,dz,r,margin) in enumerate(h[i]):
            if t<=0 or margin>.16:continue
            # Take commands preceding the crossing, excluding a previous gate.
            end=int(np.ceil(t*10-1.e-6))
            sl=lane[max(0,end-6):end]
            sl=sl[(sl[:,0]==gate)&(sl[:,-1]>.5)]
            if not len(sl):continue
            first=sl[0]
            sat=(np.abs(sl[:,3])>=.99).sum()
            detail.writerow([mode,name,seed,base+7211*i,speed,gap,int(m[i,1]),gate+1,
                 *np.round([t,dy,dz,r,margin,first[1],first[2],first[3],first[4],first[5],first[6],first[7]],6),len(sl),sat])
    assert (m[:,1]!=3).sum()+((h[:,:,0]>0)&(h[:,:,4]<0)).sum()==128
    return score(m,h)

def generate(mode,step,w,net,seed):
    return Controller(w,net,params(coefficients(mode,seed,step)),FAST)

def check(dest='development',variants=(0,8,16,24,32),factory=generate,methods=METHODS):
    sim=Fleet()
    begin=time.perf_counter()
    log=DIR/(dest+'.csv')
    debug=DIR/(dest+'-tight.csv')
    with log.open('x',newline='') as fp,debug.open('x',newline='') as events:
        writer=csv.writer(fp)
        writer.writerow(['mode','candidate','seed','base','speed','gap',*COLS,'wall'])
        detail=csv.writer(events)
        detail.writerow('mode,candidate,seed,course,speed,gap,result,gate,t,dy,dz,radius,margin,vx,ux,uy,uz,age,estimated_dx,seen,ticks,side_saturation'.split(','))
        for mode in methods:
            for variant in variants:
                total=[]
                for seed,b,v,q in experiments():
                    w,a,_=components(mode,seed)
                    model=factory(mode,variant,w,a,seed)
                    result=run(sim,mode,model,b,v,q,seed,variant,detail)
                    writer.writerow([mode,variant,seed,b,v,q,*result,time.perf_counter()-begin])
                    fp.flush()
                    events.flush()
                    total.append(result)
                z=np.sum(total,axis=0)
                print(mode,variant,z[1],z[2],round(z[6]/z[1],5),z[-2:],round(time.perf_counter()-begin,3),flush=True)

if __name__=='__main__':check()
