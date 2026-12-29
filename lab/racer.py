"""Feedback comparisons. All constants are fixed for an entire flight."""
from pathlib import Path
import argparse,os,sys
from course import *
if __name__=='__main__' and 'planwidth' in sys.argv[1:]:
    os.environ['FILTER_WIDTH']='96'
from feedback import *
import pilot
from governor import reserve,Caution
from spacing import geometry,Vertical
from functools import partial
from dataclasses import replace
from arrival import choice,Arrival,Settings
from variants import ADDITIONAL,MAPPING,best_learned

ROLES={
   'firstplan':'flight','awareppo':'ppo','awaremotion':'motion',
   'learned':'flight','fittedhead':'flight','sameclock':'flight','noanchor':'flight','nolateral':'flight','noprogress':'flight','nocruise':'flight',
   'refined':'flight','fixed':'flight','direct':'flight',
   'planmotion':'motion','plancritic':'critic','planwidth':'flight','planinitial':'initial','planppo':'ppo',
   'staticpos':'flight','noaim':'flight','nobias':'flight','noage':'flight',
   'tunedppo':'ppo','tunedmotion':'motion','noguard':'flight','norisk':'flight',
   'oldjoint':'flight','oldppo':'ppo','oldmotion':'motion','noprior':'flight','noclimb':'flight'
}
FULL={'refined','firstplan','awareppo','awaremotion','learned','fittedhead','sameclock','noanchor','nolateral','tunedppo','tunedmotion','norisk','noguard'}
for role in ADDITIONAL:
    ROLES[role]=ROLES[MAPPING[role][0]]
FULL.update(ADDITIONAL)

def components(mode,seed,original=False):
    assert (H==96)==(mode=='planwidth')
    w=load_world(weights(seed))
    w.controller_seed=seed
    label=ROLES[mode]
    if label=='initial':
        a=actor()
        with torch.no_grad():
            a.skip.bias[0]=.075
            a.skip.weight[0]=torch.tensor([-.11,-.1])
        a.eval()
    else:
        a=load_actor(('width/' if H==96 else '')+f'{label}-{seed}/actor.pt')
    source=label if mode in ('tunedppo','tunedmotion','oldppo','oldmotion','awareppo','awaremotion',*ADDITIONAL) else 'flight'
    ckpt='feedback' if original else 'selected'
    p=params() if mode=='fixed' else params(np.load(f'{source}-{seed}/{ckpt}.npy',allow_pickle=False))
    if mode=='nobias':p[:,11]=0.
    if mode=='noage':p[:,14:]=0.
    return w,a,p

def control(sim,w,a,base,loss,first,span,p,mode='refined',governor=None,**kw):
    return race(sim,w,a,base,loss,first,span,p,
        mode='noprojection' if mode=='direct' else mode,
        guard=None if mode=='noguard' else partial(reserve,threshold=.395),
        uncertainty=None if mode=='norisk' else (governor or Caution(.52,.30,.72)),**kw)

def deploy(sim,w,a,base,loss,first,span,p,mode='refined',**kw):
    # The actor, weights and inner rollout stay fixed. Use both checks on
    # the same basis for every planner-assisted policy, including swaps.
    old=mode in ('oldjoint','oldppo','oldmotion')
    governor=None
    adjust=None if old or mode=='noprior' else partial(geometry,blend=1.)
    if not old and mode not in ('tunedppo','tunedmotion','firstplan'):
        cfg=choice(MAPPING[mode][0]) if mode in ADDITIONAL else choice()
        if mode=='sameclock':cfg=replace(cfg,mix=1.,kind=0)
        if mode=='planwidth':cfg=replace(cfg,mix=0.)
        if mode=='learned':cfg=replace(cfg,mix=1.)
        if mode=='fittedhead':cfg=Settings(**best_learned())
        if mode=='noanchor':cfg=replace(cfg,contraction=0.)
        if mode=='nolateral':cfg=replace(cfg,lateral=0.)
        if mode=='noclimb':cfg=replace(cfg,climb=False)
        if mode=='noprogress':cfg=replace(cfg,progress=0.,terminal=0.,final=0.,straight=0.)
        if mode=='nocruise':cfg=replace(cfg,cruise=0.)
        if mode=='norisk':cfg=replace(cfg,mix=0.,contraction=0.)
        governor=Arrival(w.controller_seed,cfg)
        if mode!='norisk':adjust=partial(governor.aim,base=adjust)
    return control(sim,w,a,base,loss,first,span,p,mode=mode,governor=governor,
         geometry=adjust,pace=governor.pace if governor and mode!='norisk' else None,
         objective=governor.preferred if governor and mode!='norisk' else None,
         reserve_turn=None if old else (governor.limit_turn if governor else Vertical()),**kw)

def grade(mode,seed,dev=False):
    sim=Fleet()
    w,a,p=components(mode,seed)
    pilot.INTERCEPT=0. if mode=='noaim' else .7
    dest=Path('preview/controlled' if dev else 'scores')
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/f'{mode}-{seed}.csv'
    if file.exists():return
    tic=time.perf_counter()
    records=[]
    with file.with_suffix('.tmp').open('w',newline='') as stream:
        wr=csv.writer(stream);wr.writerow(HEADER)
        cases=((2.,16),(2.,20)) if dev else CONDITIONS
        layouts=(1140000000,1142000000,1144000000,1146000000) if dev else BASES
        for speed,span in cases:
            if not dev and mode not in FULL and span!=16:continue
            sim.lib.set_gate_speed(C.c_double(speed))
            for base in layouts:
                first=starts(base)
                deploy(sim,w,a,base,.12,first,np.full(N,span),p,mode=mode)
                emit(wr,sim,mode,seed,base,speed,span)
                if speed==2. and span==16 and mode in ('refined','staticpos','noaim','noage'):
                    for i,lane in enumerate(hits(sim)):
                        for j,(t,dy,dz,r,clear) in enumerate(lane):
                            if t>0:records.append([seed,base+7211*i,j+1,first[i]/10,
                                *np.round([t,dy,dz,r,clear],7)])
                stream.flush()
    if records:
        with (dest/f'crossings-{mode}-{seed}.csv').open('w',newline='') as stream:
            wr=csv.writer(stream)
            wr.writerow(['seed','course','gate','start_s','time','dy','dz','radius','margin'])
            wr.writerows(records)
    file.with_suffix('.tmp').replace(file)
    print(mode,seed,'done',time.perf_counter()-tic,flush=True)
if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('mode',choices=ROLES)
    cmd.add_argument('--seed',type=int,choices=SEEDS)
    cmd.add_argument('--dev',action='store_true')
    arg=cmd.parse_args()
    for seed in ([arg.seed] if arg.seed else SEEDS):
        grade(arg.mode,seed,arg.dev)
