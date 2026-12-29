"""Development only. No confirmation launch, even if passed a course by mistake."""
from racer import *
from arrival import Settings,Arrival
from dataclasses import replace,asdict
from course import PILOT_BASES

# All controllers and seeds use the same candidate settings.
CANDIDATES={
    'previous':None,
    'damp':Settings(contraction=.60),
    'middle':Settings(contraction=.95),
    'soft':Settings(contraction=.80,anchor_from=.09,anchor_width=.34,tail=.18),
    'steady':Settings(contraction=.82,anchor_from=.12,anchor_width=.30,tail=.18,onset=.26,gain=.61,age=.20,floor=2.35,second=.9),
    'dtable':Settings(contraction=.82,anchor_from=.12,anchor_width=.30,tail=.18,onset=.26,gain=.61,age=.20,floor=2.35,second=.9,mix=0.),
    'quantile':Settings(),
    'short':Settings(onset=.26,gain=.69,second=.90,age=.20,floor=2.35),
    'reserve':Settings(onset=.25,gain=.66,second=1.,age=.15,floor=2.20,tail=.30),
    'speed':Settings(onset=.24,gain=.28,second=1.,age=.15,floor=2.15,tail=.18,cost=1.),
    'table':Settings(onset=.24,gain=.28,second=1.,age=.15,floor=2.15,cost=1.,mix=0),
}
for tag,parent in [('turn','middle'),('bend','steady'),('fixedturn','dtable')]:
    CANDIDATES[tag]=replace(CANDIDATES[parent],lateral=.68)
CANDIDATES.update(
    blend=replace(CANDIDATES['bend'],mix=.5),
    early=replace(CANDIDATES['bend'],mix=.5,lateral=.85,miss=.23,saturation=.55),
    settle=replace(CANDIDATES['bend'],lateral=.75,mix=.50,onset=.22,age=.15,second=1.,floor=2.25,tail=.3))
CANDIDATES.update(
    conditional=replace(CANDIDATES['turn'],cruise=2.45),
    ceiling=replace(CANDIDATES['bend'],cruise=2.45),
    pooled=replace(CANDIDATES['blend'],cruise=2.45),
    lookup=replace(CANDIDATES['fixedturn'],cruise=2.45),
    wider=replace(CANDIDATES['turn'],cruise=2.20,onset_cruise=.32,tail=.20),
    pace=replace(CANDIDATES['turn'],cruise=2.4,mix=.62,tail=.15,second=.95),
)
CANDIDATES.update(
    finish=replace(CANDIDATES['ceiling'],final=.28),
    final=replace(CANDIDATES['ceiling'],final=.55),
    straight=replace(CANDIDATES['ceiling'],final=.45,straight=.12),
    line=replace(CANDIDATES['ceiling'],final=.45,straight=.27),
    countline=replace(CANDIDATES['lookup'],final=.45,straight=.12),
)
CANDIDATES.update(
    window=replace(CANDIDATES['ceiling'],progress=.14,terminal=.42),
    race=replace(CANDIDATES['ceiling'],progress=.28,terminal=.58),
    edge=replace(CANDIDATES['ceiling'],progress=.28,terminal=.58,slack=.29,caution=.95),
    wide=replace(CANDIDATES['ceiling'],progress=.4,terminal=.64,slack=.45,caution=.6),
    rapid=replace(CANDIDATES['ceiling'],progress=.56,terminal=.72),
)
for config in ['window','race','edge','wide','rapid']:
    CANDIDATES['tab'+config]=replace(CANDIDATES[config],mix=0.)
# First look at cases, before comparing any settings across seeds.
SCREENS=[
    (62,1150000000,2.,20),(62,1152000000,2.,20),
    (64,1470000000,2.,16),(65,1410000000,2.,16),
    (63,1430000000,1.,16),(66,1450000000,1.5,16),
]
def suites(name):
    if name=='screen':return SCREENS
    if name=='gap':return [(s,b,2.,20) for s in (62,65) for b in (1150000000,1152000000,1154000000,1156000000)]
    if name=='old':return [(s,b,v,q) for s in SEEDS for v,q in ((2.,16),(2.,20),(1.,16)) for b in PILOT_BASES]
    if name=='select':
        return [(s,b,v,q) for s in SEEDS for b,v,q in (
            (1170000000,2.,16),(1172000000,2.,16),(1174000000,1.5,16),(1176000000,2.,16),
            (1100000000,2.,20),(1102000000,2.,20),(1104000000,1.,16),(1106000000,0.,16))]
    if name=='challenge':
        # Includes the main cluster of 2 s misses plus a second course group.
        return [(s,b,2.,20) for s in SEEDS for b in (1100000000,1150000000)]
    if name=='expand':
        return [(s,b,2.,q) for s in SEEDS for b,q in (
            (1110000000,16),(1112000000,16),(1114000000,20),(1116000000,20))]
    raise ValueError(name)

def run_one(sim,w,net,p,governor,base,speed,gap):
    assert base<1400000000 or base in PILOT_BASES
    sim.lib.set_gate_speed(C.c_double(speed))
    first=starts(base)
    adjust=partial(geometry,blend=1.)
    if isinstance(governor,Arrival):adjust=partial(governor.aim,base=adjust)
    return race(sim,w,net,base,.12,first,np.full(N,gap),p,
                guard=partial(reserve,threshold=.395),uncertainty=governor,
                geometry=adjust,pace=governor.pace if isinstance(governor,Arrival) else None,
                objective=governor.preferred if isinstance(governor,Arrival) else None,
                reserve_turn=governor.limit_turn if isinstance(governor,Arrival) else Vertical())[0]

def run(job,mode,candidates,part):
    sim=Fleet()
    folder=Path('sensitivity');folder.mkdir(exist_ok=True)
    for name in candidates:
        setting=CANDIDATES[name]
        trials=suites(job)
        # Alternate complete course batches between the two optional workers.
        if part is not None:trials=trials[part::2]
        tic=time.perf_counter()
        dest=folder/f'{job}-{mode}-{name}{"" if part is None else "-"+str(part)}.csv'
        if dest.exists():
            assert len(list(csv.DictReader(dest.open())))==len(trials)
            continue
        current=None;gates=finish=0;total=0.
        with dest.with_suffix('.tmp').open('w',newline='') as stream:
            wr=csv.writer(stream)
            wr.writerow(['candidate','controller','seed','base','speed','gap','n','gates','finish','time','t90','bounds','miss','clearance10','wall'])
            for seed,base,speed,span in trials:
                if current!=seed:
                    w,net,p=components(mode,seed)
                    gov=Caution(.52,.30,.72) if setting is None else Arrival(seed,setting)
                    current=seed
                meta=run_one(sim,w,net,p,gov,base,speed,span)
                ok=meta[:,1]==1
                times=meta[ok,3].astype(float)
                crossing=hits(sim)
                margin=crossing[:,:,4][crossing[:,:,0]>0]
                hits90=np.quantile(margin,.10)
                n=int(ok.sum());g=int(meta[:,2].sum())
                assert n and (meta[:,1]>0).all()
                gates+=g;finish+=n;total+=times.sum()
                t90=sorted(times)[115] if n>=116 else None
                wr.writerow([name,mode,seed,base,speed,span,N,g,n,times.sum(),t90,
                    int((meta[:,1]==2).sum()),int((meta[:,1]==3).sum()),hits90,time.perf_counter()-tic])
                stream.flush()
                print(name,mode,seed,base,speed,span,g,n,round(times.mean(),4),round(hits90,4),flush=True)
        dest.with_suffix('.tmp').replace(dest)
        print('summary',job,mode,name,gates,finish,len(trials)*N,round(total/finish,5),round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('suite',choices=['screen','gap','select','old','expand','challenge'])
    a.add_argument('candidates',nargs='+',choices=list(CANDIDATES))
    a.add_argument('--mode',choices=['refined','tunedppo','tunedmotion'],default='refined')
    a.add_argument('--part',type=int,choices=[0,1])
    opts=a.parse_args()
    run(opts.suite,opts.mode,opts.candidates,opts.part)
