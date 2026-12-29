"""Reconstruct error at the eventual missed crossing, using labels only after the run."""
from racer import *
from governor import Caution
from calibrate import VALID
from collections import defaultdict
def inspect(sim,base,speed,mode,seed,span=16):
    assert base not in BASES
    w,a,p=components(mode,seed)
    sim.lib.set_gate_speed(C.c_double(speed))
    first=starts(base)
    seq=[]
    def trace(t,s,g,u,k,live,cmd):
        seq.append((s.clone(),g[:,:,:8].clone(),g[:,:,-2:].clone(),k.clone(),cmd.clone(),sim.dump()[:,22::6]))
    m,_=control(sim,w,a,base,.12,first,np.full(N,span),p,mode=mode,callback=trace)
    # From here on the result is immutable. Pull the actual center at each
    # missed crossing to judge all the earlier forecasts of the same target.
    c=hits(sim)
    for i in np.where(m[:,1]==3)[0].tolist():
        j=int(m[i,2]);hit=c[i,j];end=hit[0]
        target=torch.empty(N,8,3)
        sim.lib.future_labels(C.c_double(end-sim.record(i)[0]),C.c_void_p(target.data_ptr()))
        truth=target[i,j].numpy()
        print(mode,seed,base,i,'gate',j+1,'time',round(end,3),'margin',round(hit[4],4),'blackout',first[i]/10,round((first[i]+span)/10,1),'dxdy',hit[1:3].round(3),flush=True)
        n=0
        for t,(s,g,info,k,cmd,ok) in enumerate(seq):
            if t*.1>end:break
            n+=int(ok[i,j])
            ix=j-int(k[i])
            if ix not in [0,1] or end-t*.1>2.1:continue
            z=g[i,ix].numpy()
            age=info[i,ix,1].item()
            omega=max(z[7],.01)
            dt=end-t*.1
            center=z[:3].copy()
            center[1:]+=z[5:7]*(np.cos(dt*omega)-1)+z[3:5]*np.sin(dt*omega)/omega
            e=center-truth
            yield [mode,seed,base,i,j+1,end,hit[4],first[i]/10,t/10,ix,n,age,float(s[i,7]),
                    float(truth[0]-s[i,0].item()),*e,*(hit[1:3]-e[1:]),*cmd[i].tolist()]
def main():
    sim=Fleet()
    with open('residual-cases.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['actor','seed','base','lane','gate','miss_s','margin','start','time','order','count','stale_s','vx','dist','dx','dy','dz','point_y','point_z','ux','uy','uz'])
        for seed in SEEDS:
            log=list(csv.DictReader(open(f'flight-{seed}/selection.csv')))
            assert len(log)==16
            xs=list(csv.DictReader(open(f'flight-{seed}/validation.csv')))
            chosen=np.load(f'flight-{seed}/selected.npy')
            step=next(row['step'] for row in xs if np.allclose(chosen,[float(row[name]) for name in KEYS]))
            for row in log:
                if row['step']==step and int(row['miss']):
                    wr.writerows(inspect(sim,int(row['base']),float(row['speed']),'refined',seed))
                    f.flush()
if __name__=='__main__':main()
