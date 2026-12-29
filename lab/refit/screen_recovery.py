"""Development only. Cases chosen by failure of an earlier controller."""
import csv
from dataclasses import replace,asdict
import time,json
import torch
import numpy as np
from fleet import Fleet
from feedback import hits
from bounded.telemetry import collect
from bounded.development import score,COLS
from crossgate.platforms import inputs,reference
from .locks import DIR,verify
from .layouts import SEEDS
from .alarms import prior
from .recovery import Variant,pilot

BASE=Variant()
PILOTS={
    'plain':replace(BASE,lag=-1),
    'now':replace(BASE,lag=0),
    'four':BASE,
    'six':replace(BASE,lag=6),
    'fast':replace(BASE,factor=1.75,lag=-1),
    'both':replace(BASE,factor=1.75),
}
HEAD='name seed base speed gap'.split()+COLS+'offered used braked rms lateral peak throughputMsPerCommand elapsed'.split()

def cases():
    # Includes all lanes in every batch (not just the ones that missed).
    with (DIR/'approach.csv').open() as f:
        result=sorted({(int(q['seed']),int(q['block']),float(q['speed']),int(q['gap']))
                       for q in csv.DictReader(f)})
    assert len(result)==8 and set(z[0] for z in result)<=set(SEEDS)
    for seed,b,v,k in result:assert (b,v,k) in prior(seed)
    return result

def compare(sim,selected,settings,folder,batches=None):
    folder.mkdir(exist_ok=True)
    plan=folder/'plan.json'
    full=dict(cases=[list(r) for r in (cases() if batches is None else batches)],pilots={k:asdict(v) for k,v in settings.items()})
    if not plan.exists():
        with plan.open('x',encoding='utf8') as file:json.dump(full,file,indent=1)
    saved=json.loads(plan.read_text())
    # The first two screens predate the optional progress check. All
    # omitted flags have the original disabled default.
    saved['pilots']={k:asdict(Variant(**v)) for k,v in saved['pilots'].items()}
    assert saved==full
    for key in selected:
        spec=settings[key]
        start=time.perf_counter()
        c=None
        log=folder/f'{key}.csv'
        if log.exists():
            with log.open() as f:assert len(list(csv.DictReader(f)))==len(full['cases'])
            continue
        tmp=log.with_suffix('.working')
        with tmp.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(HEAD)
            rows=[]
            for seed,b,v,gap in full['cases']:
                if c!=seed:call=pilot(spec,seed)
                c=seed
                then=time.perf_counter()
                meta,d=collect(sim,call,b,v,gap)
                duration=time.perf_counter()-then
                scores=score(meta,hits(sim))
                assert scores[5]==d['decisions'] and np.array_equal(meta,sim.meta)
                assert 0<=call.info[2]<=d['decisions']
                assert spec.lag>=0 or not call.info[2]
                rows.append(scores)
                w.writerow([key,seed,b,v,gap,*scores,*call.info,(d['changed']/d['steps'])**.5,
                    d['lat'],d['peak']/d['finish'],duration*1000./d['decisions'],time.perf_counter()-start])
                f.flush()
        tmp.rename(log)
        r=np.array(rows).sum(0)
        print(key,'misses',int(r[4]),'mean',round(r[6]/r[1],4),'within .1',int(r[11]),
              'seconds',round(time.perf_counter()-start,1),flush=True)
def run(keys):
    torch.set_num_threads(1)
    verify('diagnostic')
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    assert set(keys)<=set(PILOTS)
    compare(sim,keys or list(PILOTS),PILOTS,DIR/'braking')

if __name__=='__main__':
    import sys
    run(sys.argv[1:])
