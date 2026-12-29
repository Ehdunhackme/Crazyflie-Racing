"""Compare two steering delays using old tuning records only."""
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import csv,json,time
import numpy as np
import torch
from fleet import Fleet
from feedback import hits
from bounded.development import score,COLS
from bounded.ranking import rank,summary
from refit.locks import verify,h
from refit.layouts import DEVELOP,GRID,PRIMARY
from refit.validation import policy as settings,TRIALS,groups,PROFILES
from refit.recovery import pilot
from crossgate.platforms import inputs
from .policy import policy
from .filter import Filter

ROOT=Path('steering')
RULES={'one':Filter(lag=1),'four':Filter()}
OUTPUT=ROOT/'pilot.csv'
LOCK=ROOT/'plan.json'
FIELDS=['method','group','seed','base','speed','gap',*COLS,
    'requested','changed','moveRms','both','won','lost','delta','elapsed']

def select():
    paths=[]
    table={k:[] for k in PROFILES}
    for j,(m,name,s) in enumerate(groups()):
        if m!='joint':continue
        p=Path('refit/chunks')/f'{j:03d}.csv'
        paths.append(p)
        with p.open(newline='') as f:batch=list(csv.DictReader(f))
        assert len(batch)==len(TRIALS)
        for r,(b,v,q) in zip(batch,TRIALS):
            assert (r['mode'],r['candidate'],int(r['seed']))==(m,name,s)
            assert (int(r['base']),float(r['speed']),int(r['gap']))==(b,v,q)
            table[name].append(r)
    def slot(r):return (int(r['seed']),int(r['base']),float(r['speed']),int(r['gap']))
    def totals(k):
        batch=table[k]
        assert len(batch)==40
        return dict(candidate=k,primary=summary([r for r in batch if slot(r)[2:]==PRIMARY]),all=summary(batch))
    key=min(PROFILES,key=lambda k:rank(totals(k)))
    path=Path('refit/uniform')/(key+'.csv')
    paths.append(path)
    with path.open(newline='') as f:dev=list(csv.DictReader(f))
    assert [slot(r) for r in dev]==[(62,b,v,q) for b,(v,q) in zip(DEVELOP,GRID)]
    cases=[('failure',slot(r),r) for r in table[key] if int(r['miss'])]
    cases.extend(('ordinary',slot(r),r) for r in dev)
    assert len({sig for name,sig,r in cases})==len(cases)
    return paths,key,cases

def lock():
    verify('search')
    paths,key,cases=select()
    assert not LOCK.exists() and not OUTPUT.exists()
    paths.extend([*ROOT.glob('*.py'),ROOT/'QUESTION.md',Path('refit/search.json')])
    with LOCK.open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),
            sha256={p.as_posix():h(p) for p in sorted(paths)},pilot=key,methods={k:asdict(v) for k,v in RULES.items()},
            cases=[[name,*sig] for name,sig,r in cases]),f,indent=1)
        f.write('\n')
    print('development',key,len(cases),'batches',len(cases)*3*128,'starts')

def verified():
    doc=json.loads(LOCK.read_text())
    for p,hashcode in doc['sha256'].items():assert h(p)==hashcode,p
    paths,key,cases=select()
    assert key==doc['pilot'] and doc['methods']=={k:asdict(v) for k,v in RULES.items()}
    assert [[name,*sig] for name,sig,r in cases]==doc['cases']
    return settings('joint',key),cases

def run():
    torch.set_num_threads(1)
    begin=time.perf_counter()
    source=verify('search')
    sim=Fleet()
    assert source['machine']==inputs(sim) and source['simulator']==h(sim.lib._name)
    spec,cases=verified()
    assert not OUTPUT.exists()
    part=OUTPUT.with_suffix('.working')
    with part.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(FIELDS)
        for c,(name,(seed,b,v,q),ref) in enumerate(cases):
            for method in ('unchanged',*RULES):
                if method=='unchanged':call=pilot(spec,seed)
                else:call=policy(spec,seed,RULES[method])
                z=call(sim,b,v,q)
                u=score(z,hits(sim))
                if method=='unchanged':
                    origin=z.copy()
                    assert np.array_equal(u,np.array([float(ref[k]) for k in COLS]))
                    assert call.info==[int(ref[k]) for k in ('offered','used','braked')]
                    act=[0,0,0.]
                else:
                    n,t,s,vv=call.info
                    assert 0<=s<=t<=n and int(n)==int(u[COLS.index('decisions')])
                    act=[int(t),int(s),float(np.sqrt(vv/max(s,1)))]
                live=z[:,1]==1
                old=origin[:,1]==1
                both=live&old
                win=(live&~old).sum()
                loss=(old&~live).sum()
                dt=(np.rint(z[both,3].astype(float)*200.)-np.rint(origin[both,3].astype(float)*200.)).sum()/200.
                elapsed=time.perf_counter()-begin
                writer.writerow([method,name,seed,b,v,q,*u,*act,int(both.sum()),int(win),int(loss),dt,elapsed])
                f.flush()
                print(c,method,'win/loss',int(win),int(loss),'common shift',round(1000*dt/both.sum(),2),
                    'ms','changed',act[1],round(elapsed,2),flush=True)
    verified()
    part.rename(OUTPUT)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        assert sys.argv[1:]==['--lock']
        lock()
    else:run()
