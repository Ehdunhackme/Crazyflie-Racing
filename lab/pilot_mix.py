"""Screen the gradient ratio using a single development policy seed, before confirmation."""
from racer import *
from governor import Caution,reserve
from functools import partial

def pilot_check():
    sim=Fleet()
    w=load_world(weights(62))
    sim.lib.set_gate_speed(C.c_double(2.))
    bases=[1150000000,1152000000,1154000000,1156000000]
    out=Path('preview/gradient-screen.csv');out.parent.mkdir(exist_ok=True)
    agents=[load_actor(f'{x}flight-61/actor.pt') for x in ('','weighted-0.3/','weighted-0.7/')]
    with out.open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ratio','control','span','base','passed','finished','mean','margin10','t90'])
        for controlled,span in [(False,16),(True,16),(True,20)]:
            for ratio,a in zip([0.,.3,.7],agents):
                results=[]
                for base in bases:
                    if controlled:
                        m,_=control(sim,w,a,base,.12,starts(base),np.full(N,span),params())
                    else:m,_=fly(sim,w,a,base,.12,starts(base),np.full(N,span))
                    ok=m[:,1]==1
                    c=hits(sim)
                    row=[ratio,int(controlled),span,base,int(m[:,2].sum()),int(ok.sum()),float(m[ok,3].mean()),
                         float(np.quantile(c[c[:,:,0]>0,4],.1)),float(np.quantile(np.where(ok,m[:,3],100),.9))]
                    wr.writerow(row);f.flush()
                    results.append(row[4:])
                x=np.array(results)
                print(ratio,int(controlled),span,*x[:,:2].sum(0).astype(int),*x[:,2:].mean(0).round(4),flush=True)
if __name__=='__main__':pilot_check()
