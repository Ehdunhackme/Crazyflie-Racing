"""Repeat the branch experiment independently on each of the three fixed controllers."""
import csv,json,time,sys
from pathlib import Path
from datetime import datetime,timezone
import torch
import numpy as np
from refit.recovery import estimator
from refit.validation import policy
from branches.sim import Branch,branch_path
from fleet import Fleet
from crossgate.platforms import inputs
from tempo.branch import collect,join
from tempo.fit import train,STEPS,BATCH
from tempo.command import EVERY
from .lock import DIR,h,verify,LEARN,STOP,CONDITIONS,SEEDS,FAMILIES

def record(actor,seed,path,begin):
    spec=policy(actor,'guarded')
    rng=np.random.default_rng(1137621+seed)
    init,net=estimator(spec,seed)
    sim=Branch()
    series=[]
    table=[]
    try:
        for part,group in [('train',LEARN),('stop',STOP)]:
            batches=[]
            for i,b in enumerate(group):
                # A balanced set of time offsets for each full group of 8 blocks.
                offset=((i*5)+seed)%EVERY
                v,g=CONDITIONS[i%len(CONDITIONS)] if part=='train' else ((2.,16),(2.,20),(1.5,16),(2.,10))[i]
                tick=time.perf_counter()
                out,final,info=collect(sim,init,net,b,v,g,spec,rng,offset)
                data=dict(part=part,base=b,speed=v,gap=g,offset=offset,**info,
                    finished=int((final.meta[:,1]==1).sum()),
                    changed=int((out.move.abs()>1.e-5).sum()),
                    flips=int((out.target[:,2]!=0.).sum()),seconds=time.perf_counter()-tick)
                table.append(data)
                batches.append(out)
                print(part,i+1,len(out.obs),data['flips'],round(time.perf_counter()-begin,2),flush=True)
            rows=join(batches)
            torch.save(rows._asdict(),path/(part+'.pt'))
            series.append(rows)
    finally:sim.close()
    with (path/'collect.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return series

def fit(actor,seed,manifest):
    assert actor in FAMILIES and seed in SEEDS
    path=DIR/"trained"/f'{actor}-{seed}'
    tmp=path.with_suffix('.working')
    if path.exists():
        check(actor,seed)
        return
    tmp.mkdir(parents=True)
    start=time.perf_counter()
    when=datetime.now(timezone.utc).isoformat()
    cpu=time.process_time()
    data=record(actor,seed,tmp,start)
    stats=train(seed,tmp,*data)
    assert stats['params']==14114
    # The first joint fit shares all inputs with the development pilot.
    # Repeating its training is a check, never another independent seed.
    if actor=='joint' and seed==62:
        ref=Path('tempo/development/62')
        for k in ('train.pt','stop.pt','selected.pt'):
            old=torch.load(ref/k,weights_only=True,map_location='cpu')
            new=torch.load(tmp/k,weights_only=True,map_location='cpu')
            assert old.keys()==new.keys()
            for key,x in old.items():assert torch.equal(x,new[key]),(k,key)
        assert h(ref/'loss.csv')==h(tmp/'loss.csv')
    stats.update(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,utc=when,
            actor=actor,seed=seed,steps=STEPS,batch=BATCH,training=h(DIR/'training.json'),
            branch=manifest['branch'],sha={p.name:h(p) for p in sorted(tmp.iterdir())})
    with (tmp/'record.json').open('x') as f:json.dump(stats,f,indent=1,allow_nan=False)
    tmp.rename(path)
    check(actor,seed)
    print(actor,seed,stats['train'],stats['selected'],round(stats['seconds'],2),'done',flush=True)

def check(actor,seed):
    path=DIR/'trained'/f'{actor}-{seed}'
    doc=json.loads((path/'record.json').read_text())
    assert doc['training']==h(DIR/'training.json') and (doc['actor'],doc['seed'])==(actor,seed)
    assert set(doc['sha'])=={'train.pt','stop.pt','selected.pt','loss.csv','collect.csv'}
    for k,d in doc['sha'].items():assert h(path/k)==d,(path,k)
    return doc

def run(jobs):
    torch.set_num_threads(1)
    assert jobs and len(jobs)==len(set(jobs))
    manifest=verify("training")
    assert manifest['actors']==list(FAMILIES) and manifest['seeds']==list(SEEDS)
    assert manifest['branch']==h(branch_path())
    sim=Fleet()
    assert inputs(sim)==manifest['machine'] and h(sim.lib._name)==manifest['simulator']
    del sim
    for task in jobs:
        actor,seed=task.split('-')
        fit(actor,int(seed),manifest)
    verify("training")

if __name__=='__main__':run(sys.argv[1:])
