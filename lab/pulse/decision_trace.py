"""One matched action intervention. A training case, excluded from all score tables."""
import csv,json,time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from bounded import capture
from .split_view import show
from branches.train_data import reset_state,measure,step
from branches.student import innovation
from course import starts
from pilot import physics,C
from fleet import Fleet
from refit.validation import policy
from refit.recovery import act,estimator
from tempo.command import pulse,SIZE,WIDTH,SPAN,features
from tempo.branch import Pair,endpoint
from tempo.fly import choose
from .controller import Option,load
from .lock import DIR,h,verify

OUT=DIR/'example'
SEED=62

def case():
    folder=Path('tempo/development/62')
    doc=json.loads((folder/'record.json').read_text())
    for k in ['train.pt','collect.csv','selected.pt']:assert h(folder/k)==doc['sha'][k]
    data=Pair(**torch.load(folder/'train.pt',weights_only=True,map_location='cpu'))
    row,=torch.where(data.target[:,2]!=0)[0].tolist()
    j=0
    with (folder/'collect.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['part']!='train':continue
            end=j+int(r['pairs'])
            if j<=row<end:
                lane=int(data.lane[row])
                tick=int(data.time[row])
                lanes=data.lane[j:end]
                mask=data.time[j:end]==tick
                amount=torch.zeros(128)
                amount[lanes[mask]]=SIZE*(2.*data.plus[j:end][mask].float()-1.)
                assert abs(float(amount[lane]))>.33 and int(r['flips'])==1
                params=(int(r['base']),float(r['speed']),int(r['gap']),lane,tick)
                return params,amount,Pair(*(x[row] for x in data)),row
            j=end
    raise ValueError('could not recover the decision')

def program(case,amount,sample):
    b,v,g,lane,tick=case
    setup=policy('joint','guarded')
    init,net=estimator(setup,SEED)
    head=load(Option(),SEED)
    @torch.no_grad()
    def run(sim,base,speed,gap):
        assert (base,speed,gap)==(b,v,g)
        sim.lib.set_gate_speed(C.c_double(v))
        prev=reset_state(sim,b,g)
        world=init()
        bias=prev.previous.clone()
        estimate=None
        moved=0.
        for t in range(200):
            x=measure(sim,world,prev)
            bias=innovation(bias,x.state,estimate)
            a,tape,*_=act(sim.lib,world,net,x,bias,setup)
            if t==tick:
                obs=features(x,tape,a,bias)
                assert torch.equal(obs[lane],sample.obs)
                run.snapshot=dict(pos=x.state[lane,:3].tolist(),
                   velocity=x.state[lane,7:10].tolist(),passed=int(x.passed[lane]),
                   views=x.count[lane].tolist(),age=tape.age[lane].tolist(),
                   offsets=tape.err[lane].tolist(),spread=tape.spread[lane].tolist(),
                   estimate=tape.t[lane].tolist(),requested=a[lane].tolist(),
                   inSamplePrediction=head(obs)[lane].tolist(),
                   adviceAtThisState=float(choose(head,x,tape,a,bias)[lane]),
                   decisionBoundary=tick%3==0)
            if tick<=t<tick+WIDTH:
                changed=pulse(sim.lib,net,x,a,amount)
                if not sim.meta[lane,1]:moved+=float(changed[lane,0]-a[lane,0])
                a=changed
            estimate=physics(x.state,a,sim.lib)
            prev=step(sim,x,a)
            if t+1==tick+SPAN or (t+1<tick+SPAN and sim.meta[:,1].all()):
                snap=endpoint(sim)
                run.outcome=snap.outcome(tick)[lane]
                run.early=snap.meta[lane].tolist()
            if sim.meta[:,1].all():break
        run.moved=moved
        return sim.meta.copy()
    return run

def run():
    torch.set_num_threads(1)
    when=time.perf_counter()
    sim=Fleet()
    assert verify('training')['simulator']==h(sim.lib._name)
    params,amount,sample,row=case()
    b,v,g,lane,tick=params
    items={'stay':('Original request',torch.zeros_like(amount)),
           'change':('Change for 0.2 s',amount)}
    outcome=[]
    clips=[]
    record={}
    for name,(label,u) in items.items():
        ctrl=program(params,u,sample)
        assert name not in capture.LABELS
        try:
            capture.LABELS[name]=label
            clip=capture.record(sim,ctrl,name,b,lane,SEED,v,g)
        finally:del capture.LABELS[name]
        outcome.append(ctrl.outcome)
        clips.append(clip)
        record[name]=dict(decision=ctrl.snapshot,delta=ctrl.moved,end=ctrl.outcome.tolist(),
            before=ctrl.early,final=sim.meta[lane].tolist(),
            crossings=[c for c in clip['crossings'] if c[0]>0])
    assert record['stay']['decision']==record['change']['decision']
    assert abs(float(sample.move)-record['change']['delta'])<1.e-7
    assert np.array_equal((outcome[1]-outcome[0]).astype(np.float32),sample.target.numpy())
    assert clips[0]['motion'][:tick*20+1]==clips[1]['motion'][:tick*20+1]
    assert clips[0]['commands'][:tick]==clips[1]['commands'][:tick]
    assert clips[0]['images'][:tick+1]==clips[1]['images'][:tick+1]
    doc=dict(block=b,lane=lane,course=b+7211*lane,peak=v,blackout=int(starts(b)[lane]),
          span=g,tick=tick,row=row,value=float(amount[lane]),sample=sample.target.tolist(),
          runs=record)
    OUT.mkdir(exist_ok=True)
    for name,d in [('case',doc),*zip(items,clips,strict=True)]:
        path=OUT/(name+'.json')
        if path.exists():assert json.loads(path.read_text())==d
        else:
            with path.open('x') as f:json.dump(d,f,allow_nan=False,separators=(',',':'))
    show(doc,clips)
    print('verified target at',row,doc['course'],tick,doc['value'],doc['sample'],round(time.perf_counter()-when,2))

if __name__=='__main__':run()
