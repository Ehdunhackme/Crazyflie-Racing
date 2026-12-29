"""Durable runner. One process per worker with no GPU or shared simulator."""
import csv,json,time,sys
from pathlib import Path
import numpy as np
import torch
from course import HEADER,emit
from bounded.telemetry import collect
from fleet import Fleet
from .controller import make
from crossgate.platforms import inputs,backend,ensure_source
from .logs import RACES,readfile,single
from .lock import DIR,verify,h
from .layouts import SEEDS
from .layouts import TEST

def dependencies(sim):
    scope=json.loads((DIR/'test.json').read_text())['runner']
    doc=verify('test',scope)
    assert doc['simulator']==h(sim.lib._name) and doc['machine']==inputs(sim)
    for key in ('course','pilot','world','fleet','feedback','crossgate.policy','crossgate.finish','pulse.controller','pulse.rule','tempo.command','tempo.fly','refit.controller','refit.recovery','refit.stream'):
        file=Path(*key.split('.')).with_suffix('.py')
        assert Path(sys.modules[key].__file__).resolve()==file.resolve()
        assert h(file)==doc['sha256'][file.as_posix()]
    return doc

def run(sim,manifest,role,seed):
    row=manifest['plans'][role]
    cells=[tuple(t) for t in row['cells']]
    path=RACES/f'{role}-{seed}.csv'
    marker=path.with_suffix('.json')
    partial=path.with_suffix('.working')
    if marker.exists():
        single(role,seed,cells,manifest['simulator'])
        return
    wall=time.perf_counter()
    cpu=time.process_time()
    jax=role=='dreamer'
    if jax:assert ensure_source()==manifest['revision']
    runner=make(row['spec'],seed)
    versions=getattr(runner,'jaxVersions',None)
    assert bool(versions)==jax
    if jax:assert all(backend()['deps'][k]==v for k,v in versions.items())
    blocks=[]
    finished=[]
    with partial.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(HEADER)
        for v,q in cells:
            for b in TEST:
                r,stats=collect(sim,runner,b,v,q)
                assert (r[:,1]>0).all() and np.isfinite(r).all() and np.array_equal(r,sim.meta)
                if hasattr(runner,'info'):
                    offered,used,*other=runner.info
                    assert len(other)==int('new' in row['spec'] or 'pulse' in row['spec'])
                    if other:
                        assert 0<=other[0]<=stats['decisions']
                        stats['braked']=other[0]
                    assert 0<=used<=offered<=stats['decisions']
                    stats.update(offered=offered,used=used)
                if 'pulse' in row['spec']:
                    x=runner.pace
                    assert x['decisions']==stats['decisions']
                    assert 0<=x['blocked']<=x['throttle']<=x['eligible']<=x['decisions']
                    assert 0<=x['steered']<=x['steerCheck']<=x['decisions']
                    stats['pace']=x
                blocks.append(stats)
                emit(writer,sim,role,seed,b,v,q)
                f.flush()
            finished.append(time.perf_counter()-wall)
            print(role,seed,v,q,'completed',round(finished[-1],2),flush=True)
    readfile(partial,role,seed,cells)
    if path.exists():
        # Recheck a missing marker without replacing any recorded outcomes.
        assert h(path)==h(partial)
        partial.unlink()
    else:partial.rename(path)
    content=dict(mode=role,seed=seed,digest=h(path),elapsed=time.perf_counter()-wall,
        cpuSeconds=time.process_time()-cpu,decisions=sum(r['decisions'] for r in blocks),
        simulator=h(sim.lib._name),torchVersion=str(torch.__version__),backend='jax-cpu-f32' if jax else 'torch-cpu-f32',
        machine=inputs(sim),jax=versions,
        blocks=len(blocks),cumulative=finished,control=blocks)
    staging=marker.with_suffix('.ready')
    staging.write_text(json.dumps(content,indent=1,allow_nan=False)+'\n',encoding='utf8')
    staging.rename(marker)
    single(role,seed,cells,manifest['simulator'])

def main(items):
    torch.set_num_threads(1)
    sim=Fleet()
    manifest=dependencies(sim)
    RACES.mkdir(exist_ok=True)
    assert len(items)==len(set(items))
    assert len(items)==1 or not any(x.startswith('dreamer-') for x in items)
    for token in items:
        role,number=token.rsplit('-',1)
        assert role in manifest['plans'] and int(number) in SEEDS
        run(sim,manifest,role,int(number))
    dependencies(sim)

if __name__=='__main__':main(sys.argv[1:])
