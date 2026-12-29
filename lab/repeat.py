"""Replay the earlier 328/768 test. These layouts are no longer unseen."""
from racer import *
sim=Fleet()
sim.lib.set_gate_speed(C.c_double(2.))
with open('repeat.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['seed','course','result','gates','seconds'])
    for seed in [62,63,64]:
        world,a,p=components('refined',seed)
        for base in [1760000000,1780000000]:
            first=np.random.default_rng(base).integers(18,45,N)
            m,_=deploy(sim,world,a,base,.12,first,np.full(N,16),p)
            for i,z in enumerate(m):
                out.writerow([seed,base+i*7211,int(z[1]),int(z[2]),round(float(z[3]),4)])
        f.flush()
