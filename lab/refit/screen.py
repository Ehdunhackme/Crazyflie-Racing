"""Score a fixed, numerical correction on the observer validation split."""
import argparse
import csv
from pathlib import Path
import time
import torch

from crossgate.fit import predictions, evaluate
from crossgate.pilot import readout
from crossgate.prefixes import chunk,prefix_index
from world import load_world,weights
from . import geometry as G

ROOT=Path('refit')
COLUMNS=('name','group','horizon','n','xyz','arrival','over500','over595','p975','mse','dx','seconds')

def parts(seed,only_valid=True,quality=False):
    """Batches are *complete* groups, including context-only siblings."""
    blob=torch.load('observations.pt',weights_only=True,map_location='cpu',mmap=True)
    tracks,truth,lens,layout,valid=blob
    assert len(tracks)==59868 and valid.sum()==7471 and (lens<=G.WINDOW).all()
    assert not set(layout[valid].tolist())&set(layout[~valid].tolist())
    # This is a complete layout split. Filtering takes place before batching.
    rows=torch.where(valid if only_valid else lens>0)[0]
    idx=torch.unique_consecutive(layout[rows],return_counts=True)[1]
    cuts=[0,*idx.cumsum(0)[47::48].tolist()]
    if cuts[-1]!=len(rows):cuts.append(len(rows))
    rng=torch.Generator().manual_seed(90141)
    net=load_world(weights(seed))
    model=readout('trained','shared',seed)
    for a,b in zip(cuts,cuts[1:]):
        part=[x[rows[a:b]] for x in blob]
        trace=rng.get_state()
        row,j=prefix_index(part[2],part[4],rng)
        rng.set_state(trace)
        data=chunk(*part,net,rng)
        assert torch.equal(j+1,data['n']) and torch.equal(data['course'],part[3][row])
        assert torch.equal(data['time'],part[0][row,j,0])
        prior=predictions(model,data,torch.arange(len(j)))
        tape=G.observations(part[0])
        data['shared']=prior
        new,e,stats=[],[],[]
        for block in torch.arange(len(j)).split(384):
            history=G.restrict(tape[row[block]],j[block])
            p,signals=G.adjust(prior[block],history)
            new.append(p)
            e.append(signals)
            if quality:
                from .gain import features
                stats.append(features(prior[block],p,history,signals))
        if quality:data['quality']=torch.cat(stats)
        data['geom']=torch.cat(new)
        data['evidence']=torch.cat(e)
        assert torch.isfinite(data['evidence']).all() and torch.isfinite(data['geom']).all()
        yield data

def proposals(data):
    p=data['shared']
    delta=data['geom']-p
    yield 'original',data['g']
    yield 'shared',p
    yield 'geometric',p+delta
    yield 'quarter',p+.25*delta
    shift=delta.clone()
    shift[:,1:]=0.
    yield 'depth',p+shift
    yield 'motion',p+delta-shift
    use=(data['n']>=6)[:,None]
    yield 'history',p+delta*use

@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    start=time.perf_counter()
    names=('true','course','g','shared','geom','n','valid')
    blocks=[{k:d[k] for k in names} for d in parts(seed)]
    data={k:torch.cat([part[k] for part in blocks]) for k in names}
    assert data['valid'].all() and len(data['n'])==7471*4
    idx=torch.arange(len(data['n']))
    # Plane-position MAE is a single value over all validation prefixes.
    path=ROOT/f'validation-{seed}.csv'
    with path.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(COLUMNS)
        for name,pred in proposals(data):
            dx=(data['true'][:,0]-pred[:,0]).abs().mean().item()
            for row in evaluate(data,idx,pred):
                writer.writerow((name,*row,dx,time.perf_counter()-start))
                if row[0] in ('all','2') and row[1]==2.:
                    print(name,row[0],row[2],*[round(1000*x,2) for x in [row[3],row[4],dx]],row[6],flush=True)
    print('elapsed',round(time.perf_counter()-start,2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',nargs='?',type=int,choices=range(62,67),default=62)
    run(p.parse_args().seed)
