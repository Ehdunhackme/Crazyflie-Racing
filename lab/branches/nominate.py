"""Choose one deployment per lineage before ever scoring a confirmation layout."""
from pathlib import Path
import json,csv
import torch,numpy as np
from bounded.configure import check_selection,files
from bounded.lock import freeze,verify
from bounded.development import COLS,score
from bounded.baselines import build,ORIGINAL
from bounded.decide import controller
from bounded.ranking import choose,save
from bounded.split import PRIMARY,SEEDS
from feedback import hits
from fleet import Fleet
from .preview_grid import distinct,summary,OUT,CSV,NOMINATION,write_chunk,combine
from .warm import DIR

FAMILY={
    'ours':('previous','joint','boxjoint','previewjoint'),
    'bptt':('previousbptt','motion','boxmotion','previewmotion'),
    'ppo':('previousppo','policy','boxppo','previewpolicy')
}
TRIALS=tuple((b,*s) for b,s in zip(NOMINATION,(PRIMARY,PRIMARY,PRIMARY,(2.,20),(2.,0),(1.,16))))
DATA=DIR/'nominate.csv'
RECORD=DIR/'nominated.json'

def verify_selection():
    distinct()
    check_selection()
    assert summary(CSV)==json.loads(OUT.read_text())

def commit():
    verify_selection()
    bundle,_=files([name for opts in FAMILY.values() for name in opts])
    for doc in ('l_select','preview'):
        bundle.extend(verify(doc)['sha256'])
        bundle.append('bounded/'+doc+'.json')
    bundle.extend((CSV,OUT,'bounded/selection.csv','bounded/choices.json'))
    assert not DATA.exists() and not RECORD.exists()
    freeze('nomination',bundle)

def run():
    verify('nomination')
    sim=Fleet()
    columns=['mode','candidate','seed','base','speed','gap',*COLS,'wall']
    groups=[(m,k,s) for m,profiles in FAMILY.items() for k in profiles for s in SEEDS]
    def play(chunk):
        group,role,s=chunk
        policy=build(role,s) if role in ORIGINAL else controller(role,s)
        for b,v,q in TRIALS:
            meta=policy(sim,b,v,q)
            assert np.array_equal(meta,sim.meta) and np.isfinite(meta).all() and (meta[:,1]>0).all()
            yield [group,role,s,b,v,q,*score(meta,hits(sim))]
    write_chunk('nominate',columns,groups,play)
    temp=combine('nominate',len(groups),columns,DATA)
    result=choose(temp,FAMILY,TRIALS)
    verify('nomination')
    temp.rename(DATA)
    save(result,RECORD)

def chosen():
    verify('nomination')
    verify_selection()
    saved=json.loads(RECORD.read_text())
    assert choose(DATA,FAMILY,TRIALS)==saved
    return {m:r['chosen'] for m,r in saved['board'].items()}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--lock',action='store_true')
    torch.set_num_threads(1)
    if p.parse_args().lock:commit()
    else:run()
