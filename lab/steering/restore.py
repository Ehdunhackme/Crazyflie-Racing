"""Repeat development failures and identify which command and margin moved."""
from collections import defaultdict
from pathlib import Path
import csv,math,time
import numpy as np
import torch
from feedback import hits
from fleet import Fleet
from course import starts
from refit.recovery import pilot
from .development import RULES,OUTPUT,ROOT,verified,score,COLS
from .policy import policy

def run():
    torch.set_num_threads(1)
    t0=time.perf_counter()
    settings,cases=verified()
    with OUTPUT.open(newline='') as f:
        refs={(int(x['base']),int(x['seed']),x['method']):x for x in csv.DictReader(f) if x['group']=='failure'}
    sim=Fleet()
    records=[]
    summary=[]
    for select,(seed,b,v,q),doc in cases:
        if select!='failure':continue
        baseline=None
        for name in ('unchanged',*RULES):
            saved=[]
            def store(t,x,a,tape,end):
                z=a if name=='unchanged' else end
                saved.append(torch.cat([x.state[:,:3],x.state[:,7:10],x.passed[:,None],
                               x.count[:,:1],tape.age[:,:1],tape.t[:,:1],tape.spread[:,:1],a,z],1).numpy())
            if name=='unchanged':controller=pilot(settings,seed,trace=store)
            else:controller=policy(settings,seed,RULES[name],trace=store)
            m=controller(sim,b,v,q)
            events=hits(sim)
            ref=refs[b,seed,name]
            assert np.array_equal(score(m,events),[float(ref[k]) for k in COLS])
            passed=m[:,1]==1
            if baseline is None:
                baseline=passed
                trials=np.flatnonzero(~baseline)
            assert np.sum(baseline&~passed)==int(ref['lost']) and np.sum(~baseline&passed)==int(ref['won'])
            for lane in trials:
                course=b+7211*int(lane)
                stop=math.ceil(round(float(m[lane,3])*10.,3))
                commands=np.stack(saved[:stop])[:,lane,:]
                active=np.flatnonzero(np.abs(commands[:,-3:]-commands[:,-6:-3]).max(1)>1.e-5)
                for i,item in enumerate(commands):
                    records.append((course,seed,name,i,*item))
                j=min(7,int(m[lane,2]))
                crossed=events[lane,j,0]
                margin=events[lane,j,4]
                summary.append((course,seed,name,int(starts(b)[lane]),q,j+1,crossed,margin,
                                int(passed[lane]),len(active),active[0] if len(active) else ''))
                print(course,seed,name,j+1,round(crossed,4),round(100.*margin,4),len(active),active[:5],flush=True)
    assert len(records)>0
    for title,keys,entries in [
        ('commands','course seed method tick x y z vx vy vz passed sightings age predictedTime spread ax ay az ux uy uz',records),
        ('outcomes','course seed method start gap gate time margin finished changes first',summary)]:
        with (ROOT/(title+'.csv')).open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(keys.split())
            w.writerows(entries)
    print(len(records),'command records',round(time.perf_counter()-t0,2),'s')

if __name__=='__main__':run()
