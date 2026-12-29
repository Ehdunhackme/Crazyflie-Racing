"""Run the fixed, balanced validation design for the bounded planner."""
import argparse,csv,time,sys
from pathlib import Path
import torch
from .lock import verify,freeze
from .ranking import choose,save
from .check_fit import report
from .split import SELECT,SEEDS,GRID,PRIMARY
from .candidates import OPTIONS,make
from .development import DIR,Fleet,COLS,evaluate,score

TRIALS=tuple((b,*setting) for b,setting in zip(SELECT,(PRIMARY,PRIMARY,*GRID)))
def close():
    _,files=report()
    for doc in ['fit','feedback']:
        files.extend(verify(doc)['sha256'])
        files.append(f'bounded/{doc}.json')
    files.extend(DIR/f for f in ['candidates.py','ranking.py','select.py','SELECTION.md'])
    freeze('l_select',files)

def run():
    verify('l_select')
    sim=Fleet()
    begin=time.perf_counter()
    dest=DIR/'selection.csv'
    temp=dest.with_suffix('.tmp')
    assert not dest.exists()
    with temp.open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['mode','candidate','seed','base','speed','gap',*COLS,'wall'])
        for mode,names in OPTIONS.items():
            for name in names:
                for seed in SEEDS:
                    policy=make(mode,seed,name)
                    for b,v,q in TRIALS:
                        m,h=evaluate(sim,policy,b,v,q)
                        wr.writerow([mode,name,seed,b,v,q,*score(m,h),time.perf_counter()-begin])
                        f.flush()
                print(mode,name,round(time.perf_counter()-begin,1),flush=True)
    result=choose(temp,OPTIONS,TRIALS)
    temp.rename(dest)
    save(result,DIR/'choices.json')
    verify('l_select')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lock',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.lock:close()
    else:run()
