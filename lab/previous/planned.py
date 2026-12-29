"""Replay the frozen feedback planner on several actors, without new training."""
import os,sys,argparse,csv
from pathlib import Path
from course import BASES, SEEDS, CONDITIONS, HEADER, starts, emit

here=Path.cwd()
variants={'refined':'flight','noaim':'flight','staticpos':'flight',
          'planppo':'ppo','planmotion':'motion','plancritic':'critic','planwidth':'flight','planinitial':'initial'}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=list(variants))
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--skip-existing',action='store_true')
    args=parser.parse_args()
    if args.mode=='planwidth':
        os.environ['RACE_DLL']=str(Path(os.environ.get('RACE_DLL','race.dll')).resolve())
        os.chdir('width')
        sys.path.insert(0,str(Path.cwd()))

from pilot import *
import pilot
from refine import plan,refine

def chosen():
    with (here/'planner-val.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==6
    best=min(rows,key=lambda r:float(r['objective']))
    return [float(best[k]) for k in ('gain','damping','forward','second','edge')]

@torch.no_grad()
def planned(sim,w,net,base,loss,first,span,callback=None,mode='refined'):
    config=chosen()
    h,k,u=reset(sim,base,loss,first,span)
    live=torch.ones(N,dtype=torch.bool)
    for t in range(201):
        x=sim.dump()
        next_h=observe_world(w,h,x)
        if mode=='staticpos':
            blank=(t>=first)&(t<first+span)
            next_h[blank,:,:3]=h[blank,:,:3]
        h=next_h
        s=x[:,:17]
        g=pair(h,k)
        stop=not live.any() or t==200
        action=u if stop else refine(plan(w,net,sim.lib,s,g,u),*config)
        if callback:callback(t,s,g,u,k,live,action)
        if stop:break
        sim.advance(action,False)
        u=action
        k=torch.tensor(sim.meta[:,2]).long()
        live=torch.tensor(sim.meta[:,1]==0)
    return sim.meta.copy(),None

def run():
    mode=args.mode
    if mode=='noaim':pilot.INTERCEPT=0.
    world=load_world();sim=Fleet()
    dst=here/'scores'
    dst.mkdir(exist_ok=True)
    jobs=[0] if mode=='planinitial' else ([args.seed] if args.seed else SEEDS)
    for seed in jobs:
        path=dst/f'{mode}-{seed}.csv'
        if args.skip_existing and path.exists():continue
        if mode=='planinitial':
            net=actor()
            with torch.no_grad():
                net.skip.bias[0]=.075
                net.skip.weight[0]=torch.tensor([-.11,-.1])
            net.eval()
        else:net=load_actor(f'{variants[mode]}-{seed}/actor.pt')
        records=[]
        before=time.perf_counter()
        with path.with_suffix('.tmp').open('w',newline='') as stream:
            log=csv.writer(stream);log.writerow(HEADER)
            for speed,span in CONDITIONS:
                if mode!='refined' and span!=16:continue
                for base in BASES:
                    first=starts(base)
                    sim.lib.set_gate_speed(C.c_double(speed))
                    planned(sim,world,net,base,.12,first,np.full(N,span),mode=mode)
                    emit(log,sim,mode,seed,base,speed,span)
                    if mode in ('refined','staticpos','noaim') and speed==2.:
                        for lane in range(N):
                            hits=np.zeros((8,5),np.float64)
                            sim.lib.crossings(lane,C.c_void_p(hits.ctypes.data))
                            for j,(t,dy,dz,r,clear) in enumerate(hits):
                                if t>0:records.append([seed,base+7211*lane,j+1,first[lane]/10,
                                               *np.round([t,dy,dz,r,clear],7)])
                stream.flush()
        if records:
            with (dst/f'crossings-{mode}-{seed}.csv').open('w',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['seed','course','gate','start_s','time','dy','dz','radius','margin'])
                writer.writerows(records)
        path.with_suffix('.tmp').replace(path)
        print(mode,seed,'complete',round(time.perf_counter()-before,2),flush=True)
if __name__=='__main__':run()
