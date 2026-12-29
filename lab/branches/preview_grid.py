"""Additional validation only, after the single-pass policies are fixed."""
from dataclasses import asdict
import csv,json,time
import torch
from bounded.development import COLS
from bounded.ranking import choose
from bounded.lock import freeze,verify
from bounded.split import ids,previously_used,TRAIN,DEV,SELECT,FINAL,PRIMARY,SEEDS
from bounded.decide import selected
from fleet import Fleet
from .courses import COLLECT,CHOOSE,PILOT
from .signals import HELD
from .manifest import ARMS
from .track import PREVIEWS,observe,AUX
from .warm import DIR
from .lineage import fetch


PREP=tuple(228011177+2000000*i for i in range(4))
NOMINATION=tuple(240011177+2000000*i for i in range(6))
TRIALS=tuple((b,*s) for b,s in zip(PREP,(PRIMARY,PRIMARY,(2.,20),(1.5,16))))
# A separate preview for each selected adaptation and the matched imitation.
PROFILES={k:PREVIEWS[k] for k in ('fast','assist','local','common','both')}
OPTIONS={m:tuple(PROFILES) for m in (*ARMS,'warm')}
CSV=DIR/'preview-selection.csv'
OUT=DIR/'preview.json'

def distinct():
    others=previously_used() | ids((*TRAIN,*DEV,*SELECT,*FINAL,*COLLECT,*CHOOSE,*PILOT,*HELD))
    for layouts in (PREP,NOMINATION):
        x=ids(layouts)
        assert len(x)==len(layouts)*128 and not x&others
        others|=x
        print(len(x),'new validation layouts',min(x),max(x))
def commit():
    distinct()
    data=verify('m_select')
    verify('profiles')
    files=['bounded/profiles.json','bounded/m_select.json',*data['sha256'],'bounded/decide.py','bounded/candidates.py',
           'branches/selection.csv','branches/choices.json']
    files.extend(DIR/f for f in ('signals.py','preview_grid.py','lookahead.py','track.py','tangent.py',
        'test_lookahead.py','test_tangent.py','reach.py','test_reach.py','lens.py','lens_data.py','test_lens.py','LENS.md','pilot/lens-forecast.csv','REACH.md','LOOKAHEAD.md','PREVIEW.md','nominate.py'))
    files.extend(sorted((DIR/'pilot').glob('preview-*-4.csv')))
    files.extend(('bounded/baselines.py','bounded/configure.py','bounded/race.py'))
    assert not OUT.exists() and not CSV.exists()
    from .select import OPTIONS as models,TRIALS as settings
    assert choose(DIR/'selection.csv',models,settings)==json.loads((DIR/'choices.json').read_text())
    freeze('preview',files)

def summary(path):
    out=choose(path,OPTIONS,TRIALS)
    out['active']={'preview'+k:asdict(PROFILES[r['chosen']]) for k,r in out['board'].items()}
    return out

def write_chunk(stem,columns,groups,execute):
    # A failed process can repeat its incomplete group. Each full group has
    # its own durable result. Never reselect or discard a completed one.
    folder=DIR/'chunks'
    folder.mkdir(exist_ok=True)
    for j,chunk in enumerate(groups):
        dest=folder/f'{stem}-{j:04d}.csv'
        if dest.exists():continue
        t=time.perf_counter()
        tmp=dest.with_suffix('.tmp')
        assert not tmp.exists(),tmp
        with tmp.open('x',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(columns)
            for rec in execute(chunk):
                wr.writerow([*rec,time.perf_counter()-t])
                f.flush()
        tmp.rename(dest)
        if j%5==4:print(stem,j+1,len(groups),*chunk[:2],round(time.perf_counter()-t,1),flush=True)

def combine(stem,n,columns,dest):
    begin=0.
    temp=dest.with_suffix('.tmp')
    assert not dest.exists()
    with temp.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        for i in range(n):
            with (DIR/'chunks'/f'{stem}-{i:04d}.csv').open(newline='') as src:
                rows=csv.reader(src)
                assert next(rows)==columns
                elapsed=None
                for row in rows:
                    assert len(row)==len(columns)
                    elapsed=float(row[-1])
                    writer.writerow([*row[:-1],begin+elapsed])
                assert elapsed and elapsed>0
                begin+=elapsed
    return temp

def run():
    verify('preview')
    sim=Fleet()
    columns=['mode','candidate','seed','base','speed','gap',*COLS,*AUX,'wall']
    groups=[(m,k,s) for m,profiles in OPTIONS.items() for k in profiles for s in SEEDS]
    def play(chunk):
        mode,key,seed=chunk
        label=selected(DIR/'choices.json',mode) if mode in ARMS else 'fixed'
        w,net=fetch(mode,seed,label)
        for b,v,g in TRIALS:
            data=observe(sim,w,net,b,v,g,PROFILES[key])
            yield [mode,key,seed,b,v,g,*data]
    write_chunk('preview',columns,groups,play)
    tmp=combine('preview',len(groups),columns,CSV)
    result=summary(tmp)
    verify('preview')
    tmp.rename(CSV)
    from bounded.ranking import save
    save(result,OUT)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--lock',action='store_true')
    torch.set_num_threads(1)
    if p.parse_args().lock:commit()
    else:run()
