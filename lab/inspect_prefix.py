"""Check where different dropout masks begin to influence a batch."""
import numpy as np
import racer
from trial import CANDIDATES
import pathlib
from racer import *
if not pathlib.Path('chosen.json').is_file():racer.choice=lambda *a:CANDIDATES['tabrapid']
sim=Fleet()
w,a,p=components('refined',62)
base=1140000000;first=starts(base)
sim.lib.set_gate_speed(C.c_double(2.))
def sample(span):
    rows=[]
    def capture(t,s,g,u,k,live,act):
        rows.append(np.column_stack((s.numpy(),act.numpy(),sim.dump()[:,22::6].numpy())).copy())
    deploy(sim,w,a,base,.12,first,np.full(128,span),p,mode='refined',callback=capture,limit=int(first.max())+16)
    return np.stack(rows)
r=sample(16)
for span in [40,16]:
    q=sample(span)
    select=np.arange(len(q))[:,None]<first[None,:]+16
    d=np.abs(r-q)
    where=np.argwhere(select&np.any(d>0,axis=2))
    print('span',span,'diff rows',len(where),'maxima (state, cmd, sightings)',*(d[select][:,s].max() for s in [slice(0,17),slice(17,20),slice(20,None)]))
    for t,i in where[:3]:
        print('time',t,'start',first[i],'lane',i,'max diff',d[t,i].max(),np.argmax(d[t,i]))
    print('global prefix',d[:first.min()+16].max())
    print('p99',np.quantile(d[select][:,:20],.99),'per-lane peak cmd gap',np.percentile(np.where(select,d[:,:,17:20].max(2),0.).max(0),[50,90,95,99,100]))
