"""Confirmation runner. A scored flight cannot be used to change the policy."""
import argparse
import csv,json,time,sys,os
import torch
from pathlib import Path
import numpy as np
from .split import GRID,FINAL,SEEDS,PRIMARY
from .metrics import RACES,read_one,DIR
from .baselines import build,OTHERS
from .lock import sha
from .telemetry import collect
from course import HEADER,emit
from fleet import Fleet

def check_manifest(role,seed):
    manifest=json.loads((DIR/'confirmation.json').read_text(encoding='utf-8'))
    policies=manifest['policies']
    # Validate every dependency, including the parent modules. In a compact
    # Dreamer-only workspace, check a separate predeclared dependency closure.
    subset=manifest['dreamer'] if role=='dreamer' else manifest['runner']
    for p in subset:
        digest=manifest['sha256'][p]
        if sha(p)!=digest:raise ValueError('confirmation dependency differs '+p)
    assert Path(__file__).resolve()==Path('bounded/race.py').resolve()
    for module in ('course','pilot','world','fleet','racer','feedback'):
        code=Path(sys.modules[module].__file__).resolve()
        assert code==Path(module+'.py').resolve() and sha(code)==manifest['sha256'][module+'.py'],module
    assert seed in SEEDS and role in policies
    return [tuple(k) for k in policies[role]]

def evaluate(role,seed,cpu=False,sim=None):
    torch.set_num_threads(1)
    begin=time.perf_counter()
    start=time.process_time()
    settings=check_manifest(role,seed)
    dest=RACES/f'{role}-{seed}.csv'
    marker=RACES/f'{role}-{seed}.json'
    RACES.mkdir(parents=True,exist_ok=True)
    if dest.exists() and marker.exists():
        assert sha(dest)==json.loads(marker.read_text())['digest']
        read_one(dest,role,seed,settings)
        return
    if sim is None:sim=Fleet()
    if role in OTHERS:runner=build(role,seed,cpu)
    else:
        from .decide import controller
        runner=controller(role,seed)
    if role=='dreamer':
        assert Path(sys.modules['dreamer'].__file__).resolve()==Path('dreamer.py').resolve()
        assert sha(Path(sys.modules['dreamer'].__file__))==json.loads((DIR/'confirmation.json').read_text())['sha256']['dreamer.py']
    count=0
    choices=[]
    control=[]
    with dest.with_suffix('.tmp').open('w',newline='') as stream:
        out=csv.writer(stream)
        out.writerow(HEADER)
        for v,q in settings:
            for b in FINAL:
                meta,row=collect(sim,runner,b,v,q)
                control.append(row)
                assert np.isfinite(meta).all() and np.array_equal(meta,sim.meta)
                assert (meta[:,1]>0).all()
                count+=int(np.ceil(meta[:,3]*10.-1.e-4).sum())
                emit(out,sim,role,seed,b,v,q)
                stream.flush()
            choices.append(time.perf_counter()-begin)
            print(role,seed,v,q,'complete',round(choices[-1],1),flush=True)
    read_one(dest.with_suffix('.tmp'),role,seed,settings)
    dest.with_suffix('.tmp').replace(dest)
    info=dict(mode=role,seed=seed,digest=sha(dest),elapsed=time.perf_counter()-begin,
              cpuSeconds=time.process_time()-start,decisions=count,
              simulator=sha(sim.lib._name),torchVersion=str(torch.__version__),
              backend=('jax-cpu-f32' if cpu else 'jax-cuda-bf16') if role=='dreamer' else 'torch-cpu-f32',
              blocks=len(FINAL)*len(settings),cumulative=choices,control=control)
    marker.write_text(json.dumps(info,indent=1)+'\n',encoding='utf-8')
    print(role,seed,'finished',round(info['elapsed'],2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',nargs='+')
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--cpu',action='store_true',help='Use only for the documented CPU fallback in DreamerV3.')
    args=p.parse_args()
    if 'dreamer' in args.mode:assert len(args.mode)==len(args.seeds)==1
    torch.set_num_threads(1)
    sim=Fleet()
    for role in args.mode:
        for seed in args.seeds:evaluate(role,seed,args.cpu,sim)
