"""Development comparison. The p90 lookup is fixed using observer calibration data."""
from racer import *
from governor import reserve,Caution
from functools import partial
from collections import defaultdict
def run(mode,seed,variants):
    sim=Fleet();sim.lib.set_gate_speed(C.c_double(2.))
    w,net,p=components(mode,seed,original=True)
    with open(f'preview/caution-{mode}-{seed}-{variants[0][0]}.csv','w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['base','strength','cutoff','second','span','n','ok','gates','bounds','miss','time','ticks','races','q10clear','t90'])
        for strength,q,second in variants:
            for span in (16,20):
                results=[]
                for base in (1140000000,1142000000,1144000000,1146000000):
                    fn=Caution(strength,q,second,True)
                    r,_=race(sim,w,net,base,.12,starts(base),np.full(N,span),p,
                        guard=partial(reserve,threshold=.395),uncertainty=fn)
                    ok=r[:,1]==1
                    decisions=np.stack(fn.record)
                    hits0=hits(sim)
                    n=(decisions[:,:,-1]>0)&(np.arange(len(decisions))[:,None]<10*r[:,3][None,:])
                    row=[base,strength,q,second,span,len(r),int(ok.sum()),int(r[:,2].sum()),int((r[:,1]==2).sum()),
                         int((r[:,1]==3).sum()),float(r[ok,3].mean()),int(n.sum()),int(n.any(0).sum()),
                         float(np.quantile(hits0[hits0[:,:,0]>0,4],.1)),float(np.quantile(np.where(ok,r[:,3],100),.90))]
                    log.writerow(row);f.flush()
                    results.append(row[5:])
                x=np.array(results)
                print(mode,seed,strength,q,second,span,*x[:,:5].sum(0).astype(int),*x[:,[5,7,8,9]].mean(0).round(4),flush=True)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),[tuple(map(float,t.split(','))) for t in sys.argv[3:]])
