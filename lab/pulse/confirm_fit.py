"""Check coverage, checkpoint selection, clocks and predictions for the branch pilots."""
import csv,json,math
from pathlib import Path
import torch
from tempo.branch import Pair
from tempo.command import Advantage,EVERY,SIZE,D
from tempo.fit import diagnostics,STEPS,BATCH
from .fit import check
from .lock import DIR,h,verify,SEEDS,FAMILIES,LEARN,STOP,CONDITIONS

def read(path):
    return torch.load(path,weights_only=True,map_location='cpu')

def compare(folder,report,seed):
    net=Advantage().requires_grad_(False).eval()
    net.load_state_dict(read(folder/'selected.pt'))
    with (folder/'collect.csv').open(newline='') as f:clock=list(csv.DictReader(f))
    assert len(clock)==20 and sum(float(r['seconds']) for r in clock)<=report['seconds']
    pairs=[]
    for j,(part,blocks) in enumerate([('train',LEARN),('stop',STOP)]):
        rows=[x for x in clock if x['part']==part]
        data=Pair(**read(folder/(part+'.pt')))
        size=len(data.obs)
        assert all(len(t)==size and torch.isfinite(t).all() for t in data)
        assert data.obs.shape==(size,D) and data.target.shape==(size,6)
        assert set(data.plus.tolist())=={0,1}
        assert (data.lane.min(),data.lane.max())==(0,127)
        pos=0
        for i,(r,b) in enumerate(zip(rows,blocks,strict=True)):
            v,g=CONDITIONS[i%len(CONDITIONS)] if part=='train' else ((2.,16),(2.,20),(1.5,16),(2.,10))[i]
            n=int(r['pairs'])
            sect=slice(pos,pos+n)
            offset=(i*5+seed)%EVERY
            assert (int(r['base']),float(r['speed']),int(r['gap']),int(r['offset']))==(b,v,g,offset)
            assert (data.time[sect]%EVERY==offset).all()
            assert len(set(zip(data.time[sect].tolist(),data.lane[sect].tolist(),strict=True)))==n
            assert int((data.move[sect].abs()>1.e-5).sum())==int(r['changed'])
            assert int((data.target[sect,2]!=0).sum())==int(r['flips'])
            assert int(r['extra'])>=n and int(r['original'])>=n
            pos+=n
        assert pos==size
        pairs.append(data)
    with (folder/'loss.csv').open(newline='') as f:
        loss=[(int(t['step']),float(t['train']),float(t['validation'])) for t in csv.DictReader(f)]
    assert [q[0] for q in loss]==list(range(100,STEPS+1,100))
    assert all(math.isfinite(l+r) and min(l,r)>=0. for _,l,r in loss)
    best=min(loss,key=lambda q:q[2])
    assert best[0]==report['selected'] and best[2]==report['learned']['loss']
    assert report['train']==len(pairs[0].obs) and report['params']==sum(p.numel() for p in net.parameters())
    diag=diagnostics(net,*pairs)
    for method in ('zero','constant','learned'):
        for name,value in diag[method].items():
            assert math.isclose(value,report[method][name],rel_tol=2.e-5,abs_tol=2.e-6),(method,name,value)
    if 'actor' in report:assert report['steps']==STEPS and report['batch']==BATCH
    assert diag['count']==report['count'] and diag['nontrivial']==report['nontrivial']
    return {q:sum(int(x[q]) for x in clock) for q in ('flips','original','extra','changed','pairs','forks')}

def main(dev=False):
    torch.set_num_threads(1)
    if dev:
        base=Path('tempo/development/62')
        print(compare(base,json.loads((base/'record.json').read_text()),62))
        return
    doc=verify('training')
    summary=[]
    for actor in FAMILIES:
        for seed in SEEDS:
            r=check(actor,seed)
            assert r['branch']==doc['branch']
            extra=compare(DIR/'trained'/f'{actor}-{seed}',r,seed)
            summary.append(dict(actor=actor,seed=seed,steps=r['steps'],selected=r['selected'],
                 train=r['train'],stop=r['count'],seconds=r['seconds'],cpu=r['cpu'],params=r['params'],
                 greater5=r['nontrivial'],correct=r['learned']['correct'],baseline=r['constant']['correct'],
                 mae=r['learned']['absoluteMs'],constant=r['constant']['absoluteMs'],**extra))
            print(actor,seed,r['selected'],extra['pairs'],round(r['learned']['absoluteMs'],2))
    out=DIR/'fits.csv'
    if not out.exists():
        with out.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
    else:
        with out.open(newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in summary]
    print('checked',len(summary),'jobs',sum(t['train'] for t in summary),'training pairs')

if __name__=='__main__':
    import sys
    main('--pilot' in sys.argv[1:])
