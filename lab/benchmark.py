"""Flight evaluation only. The benchmark never updates models or chooses weights."""
import argparse
import os, sys
from pathlib import Path
from course import *

here=Path.cwd()
def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['flight','hold','unshifted','critic','motion','ppo','initial','mpc','reliable','stock','small','legacy','width'])
    p.add_argument('--from-dir',type=Path)
    p.add_argument('--seed',type=int,choices=SEEDS)
    return p.parse_args()

args=arguments()
if args.mode=='width':os.environ['FILTER_WIDTH']='96'
if args.mode in ('small','legacy'):
    directory=(args.from_dir or Path(args.mode)).resolve()
    os.environ['RACE_DLL']=str(Path(os.environ.get('RACE_DLL','race.dll')).resolve())
    os.chdir(directory)
    sys.path.insert(0,str(directory))
from pilot import *
import pilot

@torch.no_grad()
def frozen(sim,world,net,base,first,span):
    h,k,u=reset(sim,base,.12,first,np.full(N,span))
    for t in range(200):
        x=sim.dump()
        v=observe_world(world,h,x)
        in_gap=(t>=first)&(t<first+span)
        v[in_gap,:,:3]=h[in_gap,:,:3]
        h=v
        u=net(feature(pair(h,k),x[:,:17],u)).clamp(-1,1)
        sim.advance(u,False)
        k=torch.tensor(sim.meta[:,2]).long()
        if sim.meta[:,1].all():break

def get_policy(mode,seed):
    if mode=='stock':return bootstrap().eval()
    if mode in ('mpc','reliable'):return None
    if mode=='initial':
        net=actor()
        with torch.no_grad():
            net.skip.bias[0]=.075
            net.skip.weight[0]=torch.tensor([-.11,-.1])
        return net.eval()
    folder=mode if mode in ('critic','motion','ppo') else 'flight'
    return load_actor(('width/' if mode=='width' else '')+f'{folder}-{seed}/actor.pt')

@torch.no_grad()
def run():
    mode=args.mode
    sim=Fleet()
    if mode=='unshifted':pilot.INTERCEPT=0.
    if mode in ('mpc','reliable'):
        from mpc import fly_mpc
        grid=list(csv.DictReader(open('mpc-validation.csv')))
        assert len(grid)==18
        val=min(grid,key=lambda z:float(z['objective']) if mode=='mpc' else (-int(z['fast']),float(z['objective'])))
        parameters=[float(val[key]) for key in ('speed','effort','look','lag','bend')]
    seeds=[0] if mode=='stock' else ([args.seed] if args.seed else SEEDS)
    dst=here/'scores'
    dst.mkdir(exist_ok=True)
    for seed in seeds:
        world=load_world() if mode in ('legacy','small','stock') else load_world(weights(seed))
        agent=get_policy(mode,seed)
        records=[]
        path=dst/f'{mode}-{seed}.csv'
        if path.exists():continue
        with path.with_suffix('.tmp').open('w',newline='') as stream:
            log=csv.writer(stream);log.writerow(HEADER)
            for speed,span in CONDITIONS:
                if mode in ('hold','unshifted','legacy','initial','stock','small','width','critic') and span!=16:continue
                for base in BASES:
                    first=starts(base)
                    sim.lib.set_gate_speed(C.c_double(speed))
                    if mode in ('mpc','reliable'):
                        fly_mpc(sim,world,base,first,speed,parameters,span)
                    elif mode=='stock':
                        sim.sensor(1,.12);sim.window(first,np.full(N,span));obs=sim.reset(base,1.)
                        for _ in range(200):
                            obs=sim.advance(agent(obs).clamp(-1,1),False)
                            if sim.meta[:,1].all():break
                    elif mode=='hold':
                        frozen(sim,world,agent,base,first,span)
                    else:
                        fly(sim,world,agent,base,.12,first,np.full(N,span))
                    emit(log,sim,mode,seed,base,speed,span)
                    if mode in ('flight','hold','unshifted') and speed==2. and span==16:
                        for lane in range(N):
                            hits=np.zeros((8,5),np.float64)
                            sim.lib.crossings(lane,C.c_void_p(hits.ctypes.data))
                            for j,(t,dy,dz,r,clear) in enumerate(hits):
                                if t>0:
                                    records.append([seed,base+7211*lane,j+1,first[lane]/10,
                                                    *np.round([t,dy,dz,r,clear],7)])
                stream.flush()
        if records:
            with (dst/f'crossings-{mode}-{seed}.csv').open('w',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['seed','course','gate','start_s','time','dy','dz','radius','margin'])
                writer.writerows(records)
        path.with_suffix('.tmp').replace(path)
        print(mode,seed,'complete',flush=True)
if __name__=='__main__':run()
