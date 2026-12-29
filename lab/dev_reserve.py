"""Choose an optional backup on completed development batches only.

All trials use the validation-selected joint controller and previously seen
development courses. The recovery exercise is separate from the common
grid for the three main controllers.
"""
import csv,time,argparse
from racer import *
from reserve import Config,flight
from trial import CANDIDATES
SCENARIOS=[(62,1140000000),(63,1150000000),(64,1142000000),(65,1144000000),(66,1146000000)]
METHODS={'basic':Config(brake=0.),'brake':Config(),'firm':Config(.68,.98,.69,.77),'drift':Config(.46,.8,.45,.55,speed=.50),
         'recover':Config(.46,.8,.45,.55,speed=.50,radius=.595),
         'strict':Config(.52,.86,.65,.70,speed=0.,radius=.595)}

def test(seed,base,length,methods,report,diagnose=False):
    w,a,p=components('refined',seed)
    sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    onset=starts(base)
    for mode in methods:
        c=METHODS[mode]
        start=time.perf_counter()
        samples=[]
        def capture(t,s,g,u,k,live,act):
            samples.append((sim.dump()[:,22::6].numpy().copy(),s.numpy().copy(),g[:,:,:8].numpy().copy()))
        u=flight(sim,w,a,base,onset,np.full(N,length),p,CANDIDATES['tabrapid'],c,callback=capture)
        ok=sim.meta[:,1]==1
        data=[mode,seed,base,length,ok.sum(),int(sim.meta[:,2].sum()),sim.meta[ok,3].sum(),int((u>0).sum()),
              int((~ok&(u>0)).sum()),int((sim.meta[:,1]==2).sum()),time.perf_counter()-start]
        report.writerow(data)
        print(mode,seed,length,'finish',ok.sum(),'passed',data[5],'time',round(data[6]/max(ok.sum(),1),3),
           'backup',data[7],'lost after backup',data[8],'bounds',data[9],flush=True)
        if diagnose:
            frames=np.stack([r[0] for r in samples])
            for i in np.flatnonzero(~ok):
                status=int(sim.meta[i,1])
                j=int(sim.meta[i,2])
                t=sim.meta[i,3]
                tick=int(np.ceil(t*10-1e-8))-1
                seen=np.flatnonzero(frames[:tick+1,i,j])
                delta=(tick-seen[-1])*.1 if len(seen) else -1.
                print('flight',i,'gate',j+1,'result',status,'sightings',len(seen),'age',round(delta,1),
                      'gap age',round(float(t)-onset[i]/10,2),'speed',round(float(samples[tick][1][i,7]),2),
                      'entry speed',round(float(samples[onset[i]][1][i,7]),2),flush=True)

if __name__=='__main__':
    import io
    parser=argparse.ArgumentParser()
    parser.add_argument('--diagnose',action='store_true')
    parser.add_argument('--methods',nargs='+',choices=list(METHODS),default=list(METHODS))
    parser.add_argument('--gaps',nargs='+',type=int,default=[16,20,32,40])
    parser.add_argument('--file',default='backup-dev.csv')
    args=parser.parse_args()
    assert not Path('frozen.json').exists()
    if args.diagnose:
        for pair in [SCENARIOS[0],SCENARIOS[4]]:
            test(*pair,40,args.methods,csv.writer(io.StringIO()),True)
    else:
        with open(args.file,'x',newline='') as f:
            report=csv.writer(f)
            report.writerow(['mode','seed','base','gap','finish','gates','finish_sum','used','lost','bounds','elapsed'])
            for seed,base in SCENARIOS:
                assert base<1200000000
                for length in args.gaps:
                    test(seed,base,length,args.methods,report)
                    f.flush()
