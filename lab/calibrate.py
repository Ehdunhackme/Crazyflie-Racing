"""Choose the feedback checkpoint after adding uncertainty and tilt checks.

Use exactly the validation conditions that selected the original checkpoint.
The training runs are left intact. No benchmark layout is loaded here.
"""
from racer import *
VALID=((1170000000,2.),(1172000000,2.),(1174000000,1.5),(1176000000,2.))

def measure(sim,w,a,p,base,speed,ticks):
    sim.lib.set_gate_speed(C.c_double(speed))
    result,_=control(sim,w,a,base,.12,starts(base),np.full(N,ticks),p)
    ok=result[:,1]==1
    trials=hits(sim)
    return [N,int(result[:,2].sum()),int(ok.sum()),float(result[ok,3].astype(float).sum()),
            int((result[:,1]==2).sum()),int((result[:,1]==3).sum()),
            int(np.ceil(result[:,3]*10.-1.e-4).sum()),float(np.quantile(trials[trials[:,:,0]>0,4],.1))]

def select(mode,seed,root='.',reselect=False):
    folder=Path(root)/f'{mode}-{seed}'
    src=folder/'validation.csv'
    dest=folder/'selection.csv'
    if dest.exists() and not reselect:return
    warm=list(csv.DictReader(src.open()))
    assert [int(row['step']) for row in warm]==[0,6,12,18]
    sim=Fleet();w=load_world(weights(seed))
    a=load_actor(folder/'actor.pt')
    t=time.perf_counter()
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['step','base','speed','n','gates','finish','time','bounds','miss','decisions','q10','wall'])
        best=None
        for row in warm:
            theta=np.array([float(row[k]) for k in KEYS])
            val=[]
            for base,speed in VALID:
                z=measure(sim,w,a,params(theta),base,speed,16)
                log.writerow([row['step'],base,speed,*z,time.perf_counter()-t]);f.flush()
                val.append(z)
            n,g,ok,elapsed,bounds,miss,decisions,_=np.sum(val,axis=0)
            rank=(g,ok,-elapsed/max(ok,1))
            if best is None or rank>best:
                best=rank;choice=int(row['step']);chosen=theta
            print(mode,seed,row['step'],int(g),int(ok),round(-rank[-1],4),int(bounds),int(miss),flush=True)
        np.save(folder/'selected.npy',chosen)
        print(mode,seed,'selected',choice,round(time.perf_counter()-t,2),flush=True)
    dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['flight','motion','ppo'])
    ap.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    ap.add_argument('--root',default='.')
    ap.add_argument('--reselect',action='store_true',help='Re-evaluate after a new feedback search')
    a=ap.parse_args()
    for seed in a.seed:select(a.mode,seed,a.root,a.reselect)
