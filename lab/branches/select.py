"""Choose each update family on the validation panel. Run after the candidate lock."""
import argparse,csv,json,time
import torch
from bounded.ranking import choose,save
from bounded.lock import verify
from bounded.development import score,COLS
from feedback import hits
from fleet import Fleet
from .lineage import OPTIONS,fetch
from .warm import DIR,SEEDS,OPTIONS as TRIALS

def run():
    verify('m_select')
    sim=Fleet()
    begin=time.perf_counter()
    dest=DIR/'selection.csv'
    tmp=dest.with_suffix('.tmp')
    assert not dest.exists()
    with tmp.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','candidate','seed','base','speed','gap',*COLS,'wall'])
        for arm,names in OPTIONS.items():
            for name in names:
                for seed in SEEDS:
                    w,net=fetch(arm,seed,name)
                    for b,v,q in TRIALS:
                        m=net.race(sim,w,b,v,q)
                        row=score(m,hits(sim))
                        writer.writerow([arm,name,seed,b,v,q,*row,time.perf_counter()-begin])
                        f.flush()
                print(arm,name,round(time.perf_counter()-begin,2),flush=True)
    result=choose(tmp,OPTIONS,TRIALS)
    tmp.rename(dest)
    save(result,DIR/'choices.json')
    verify('m_select')

if __name__=='__main__':
    torch.set_num_threads(1)
    run()
