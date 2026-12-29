"""Replay only development misses to see when the learned policy diverges."""
from pathlib import Path
import argparse
import csv
import time
import ctypes as C
import numpy as np
import torch
from .warm import SCREENS,DIR
from .courses import PILOT
from .student import Student
from pilot import load_world,weights,N
from feedback import hits
from fleet import Fleet

def run(tag='dense',method='joint',seed=62,which=('warm','8')):
    torch.set_num_threads(1)
    directory=DIR/'pilot'
    sim=Fleet()
    w=load_world(weights(seed))
    begin=time.perf_counter()
    dest=directory/f'cases-{tag}-{method}-{seed}.csv'
    with (directory/f'screen-{tag}-{method}-{seed}.csv').open() as handle:
        rows=[r for r in csv.DictReader(handle) if r['step'] in which and int(r['finish'])<128]
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('policy,seed,base,lane,speed,gap,crossing,gate,dy,dz,margin,t,active,count,age,estimated_x,estimated_y,estimated_z,gate_error,x,y,z,vx,vy,vz,ux,uy,uz,base_x,base_y,base_z,bias_x,bias_y,bias_z'.split(','))
        for r in rows:
            b,v,q=int(r['base']),float(r['speed']),int(r['gap'])
            assert (b,v,q) in SCREENS and b in PILOT
            net=Student(seed)
            version=r['step']
            path=directory/f'imitate-{seed}/residual.pt' if version=='warm' else directory/f'{tag}-imitate-{method}-{seed}/policy-{version}.pt'
            net.residual.load_state_dict(torch.load(path,weights_only=True))
            samples=[]
            def capture(j,x,a,base,z,bias):
                samples.append((j,x.state,x.gates[:,:,:8],x.gates[:,:,-1],x.passed,x.count,a,base,bias))
            m=net.race(sim,w,b,v,q,capture)
            assert int(m[:,2].sum())==int(r['gates'])
            hit=hits(sim)
            for i in np.flatnonzero(m[:,1]==3).tolist():
                k=int(m[i,2])
                end,dy,dz,_,margin=hit[i,k]
                truth=torch.zeros(N,8,3)
                sim.lib.future_labels(C.c_double(end-sim.record(i)[0]),C.c_void_p(truth.data_ptr()))
                p=truth[i,k].numpy()
                print(tag,version,b,i,k+1,round(end,3),np.round([dy,dz,margin],3),flush=True)
                for t,s,g,age,idx,n,act,a,bias in samples:
                    h=end-t*.1
                    j=k-int(idx[i])
                    if not 0<h<=1.60 or j not in (0,1):continue
                    est=g[i,j,:3].numpy().copy()
                    omega=max(.1,float(g[i,j,7]))
                    est[1:]+=g[i,j,5:7].numpy()*(np.cos(h*omega)-1)+g[i,j,3:5].numpy()*np.sin(h*omega)/omega
                    err=np.linalg.norm(est-p)
                    wr.writerow([version,seed,b,i,v,q,end,k+1,*np.round([dy,dz,margin,t*.1,1-j,float(n[i,j]),float(age[i,j]),*est,err,
                        *s[i,:3],*s[i,7:10],*act[i],*a[i],*bias[i]],5)])
        print('wall',time.perf_counter()-begin)
    dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':run()
