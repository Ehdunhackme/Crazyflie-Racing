"""Disjoint selection by family. Durable, single-use score chunks."""
import csv,json,time
from dataclasses import asdict
import numpy as np
import torch
from bounded.development import score,COLS
from bounded.configure import imports
from bounded.ranking import choose,save
from feedback import hits
from fleet import Fleet
from .layouts import SEEDS,DEVELOP,TUNE,PRIMARY,check
from .locks import DIR,freeze,verify,h
from .recovery import Variant,pilot
from crossgate.platforms import inputs,reference
from crossgate.options import FAMILIES
from .settings import PROFILES

TRIALS=tuple((b,*s) for b,s in zip(TUNE,(PRIMARY,PRIMARY,PRIMARY,(2.,20),
          (1.,16),(1.5,16),(2.,10),(2.,0)),strict=True))
MODELS={m:tuple(PROFILES) for m in FAMILIES}
COLS_ALL=['mode','candidate','seed','base','speed','gap',*COLS,'offered','used','braked','wall']
DATA=DIR/'validation.csv'
OUT=DIR/'choices.json'
PARTS=DIR/'chunks'

def groups():
    return [(m,name,s) for m,t in MODELS.items() for name in t for s in SEEDS]

def policy(m,candidate):
    return Variant(m,**PROFILES[candidate])

def summary(path):
    data=choose(path,MODELS,TRIALS)
    data['active']={m:asdict(policy(m,r['chosen'])) for m,r in data['board'].items()}
    return data

def lock():
    check()
    from crossgate.seal import verify as prior
    from .report_recovery import alarms,braking,compare
    from .shortlist import profiles
    assert profiles()==PROFILES
    old=verify('diagnostic')
    earlier=prior('search')
    assets=[*earlier['sha256'],*old['sha256'],'crossgate/search.json']
    from crossgate.validation import groups as previous_groups
    assets.extend(f'crossgate/chunks/{i:03d}.csv' for i,(mode,_,_) in enumerate(previous_groups()) if mode=='joint')
    assert not DATA.exists() and not OUT.exists() and not PARTS.exists()
    assert alarms()['batches']==40 and len(braking())==6 and len(braking(DIR/'extra'))==4 and compare()
    assert len(braking(DIR/'optional'))==5 and len(braking(DIR/'uniform'))==6
    for section in ('alarms','braking','extra','forecast','optional','uniform'):
        assets.extend(p for p in (DIR/section).iterdir() if p.suffix in ('.csv','.json'))
    assets.extend(imports(['refit/validation.py','refit/pace_screen.py','refit/test_reference.py','refit/companion.py','refit/alarms.py','refit/screen_recovery.py',
                           'refit/development.py','refit/check_predictions.py','refit/near.py',
                           'refit/courses.py','refit/test_correction.py','refit/test_reserve.py','refit/predictions.py']))
    assets.extend(DIR/n for n in ('diagnostic.json','forecasts.json','development.csv',
                  'approach.csv','RACING.md','RECOVERY.md','FRESH.md','PROGRESS.md'))
    sim=Fleet()
    if not (DIR/'origin.json').exists():assert inputs(sim)==reference()
    freeze('search',assets,profiles=PROFILES,families=FAMILIES,blocks=TRIALS,
           seedOrder=SEEDS,simulator=h(sim.lib._name),machine=inputs(sim))

def run():
    torch.set_num_threads(1)
    doc=verify('search')
    sim=Fleet()
    assert doc['simulator']==h(sim.lib._name) and doc['machine']==inputs(sim)
    assert not DATA.exists() and not OUT.exists()
    PARTS.mkdir(exist_ok=True)
    combined=[]
    prior=0.
    for i,(m,p,s) in enumerate(groups()):
        dst=PARTS/f'{i:03d}.csv'
        if not dst.exists():
            begin=time.perf_counter()
            call=pilot(policy(m,p),s)
            tmp=dst.with_suffix('.working')
            with tmp.open('w',newline='') as f:
                wr=csv.writer(f)
                wr.writerow(COLS_ALL)
                for b,v,q in TRIALS:
                    r=call(sim,b,v,q)
                    assert np.isfinite(r).all() and np.array_equal(r,sim.meta) and (r[:,1]>0).all()
                    wr.writerow([m,p,s,b,v,q,*score(r,hits(sim)),*call.info,time.perf_counter()-begin])
                    f.flush()
            tmp.rename(dst)
        with dst.open(newline='') as f:
            reader=csv.reader(f)
            assert next(reader)==COLS_ALL
            fragment=list(reader)
            assert len(fragment)==len(TRIALS)
            for row in fragment:
                assert row[:3]==[m,p,str(s)] and int(row[-4])>=int(row[-3])>=0 and 0<=int(row[-2])<=int(row[11])
                combined.append(row[:-1]+[prior+float(row[-1])])
            prior=combined[-1][-1]
        print(i+1,len(groups()),m,p,s,round(prior,2),flush=True)
    temp=DATA.with_suffix('.partial')
    with temp.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(COLS_ALL)
        writer.writerows(combined)
    result=summary(temp)
    verify('search')
    temp.rename(DATA)
    save(result,OUT)

def selected():
    verify('search')
    doc=json.loads(OUT.read_text())
    assert summary(DATA)==doc
    return {m:Variant(**d) for m,d in doc['active'].items()}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--lock',action='store_true')
    if parser.parse_args().lock:lock()
    else:run()
