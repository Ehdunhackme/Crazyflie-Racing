"""Apply the development rule on the same six blocks for all three pilots."""
import itertools,math,time,json,csv
import torch
import numpy as np
from fleet import Fleet
from bounded.development import COLS,score
from feedback import hits
from refit.recovery import pilot as original
from refit.validation import policy
from refit.locks import h
from .layout import PILOT,GRID
from .command import Advantage
from .fly import pilot
from .fit import HOME,verify_code

def assess(rows):
    wins={}
    for key in ('original','fixed','learned'):
        out=[r for r in rows if r['pilot']==key]
        assert len(out)==6
        group={n:sum(r[n] for r in out) for n in ['n','gates','finish','lt10','time','more','less',
               'both','gain','loss','delta','changed','checks']}
        group.update(sharedMs=1000.*group['delta']/group['both'],average=group['time']/group['finish'])
        wins[key]=group
    old= wins['original']
    new=wins['learned']
    good=(new['gates']>=old['gates'] and new['lt10']-old['lt10']<=3 and new['sharedMs']<=-30.)
    return dict(pilots=wins,proceed=bool(good))

def run(seed=62):
    torch.set_num_threads(1)
    root=HOME/'development'/str(seed)
    verify_code(root)
    doc=json.loads((root/'record.json').read_text())
    for f,digest in doc['sha'].items():assert h(root/f)==digest
    sim=Fleet()
    assert h(sim.lib._name)==json.loads((root/'start.json').read_text())['score']
    chosen=Advantage()
    chosen.load_state_dict(torch.load(root/'selected.pt',weights_only=True,map_location='cpu'))
    chosen=chosen.requires_grad_(False).eval()
    spec=policy('joint','guarded')
    cases={'original':original(spec,seed),'fixed':pilot(spec,seed,None),'learned':pilot(spec,seed,chosen)}
    start=time.perf_counter()
    records=[]
    with (root/'flights.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pilot','base','course','v','gap','reason','gates','time_ms','min'])
        for b,(v,q) in zip(PILOT,GRID,strict=True):
            for name,call in cases.items():
                z=call(sim,b,v,q)
                m=hits(sim)
                assert np.isfinite(z).all() and np.isfinite(m).all() and (z[:,1]>0).all()
                view=dict(zip(COLS,score(z,m),strict=True))
                current=z[:,1]==1
                clock=np.rint(z[:,3].astype(float)*200.).astype('int64')*5
                if name=='original':
                    ok=current.copy()
                    t=clock.copy()
                    extra=[0.]*6
                else:
                    extra=call.info
                    assert int(extra[-1])==view['decisions']
                either=ok&current
                line=dict(pilot=name,base=b,speed=v,gap=q,**view,both=int(either.sum()),
                     gain=int((~ok&current).sum()),loss=int((ok&~current).sum()),
                     delta=int((clock[either]-t[either]).sum())/1000.,
                     checks=int(extra[0]),more=int(extra[1]),less=int(extra[2]),
                     changed=int(extra[3]),sumAction=extra[4],elapsed=time.perf_counter()-start)
                for j in range(128):
                    dist=m[j,:,4][m[j,:,0]>0]
                    w.writerow([name,b,b+j*7211,v,q,int(z[j,1]),int(z[j,2]),clock[j],min(dist,default='')])
                f.flush()
                records.append(line)
                print(b,name,line['gates'],line['lt10'],round(line['delta']*1000./line['both'],2),
                      round(line['elapsed'],2),flush=True)
    with (root/'screen.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    decision=assess(records)
    print(json.dumps(decision),flush=True)
    with (root/'screen.json').open('x') as f:json.dump(decision,f,indent=1,allow_nan=False)

if __name__=='__main__':run()
