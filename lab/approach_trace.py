"""Diagnostic table for two earlier validation misses. No labels enter commands."""
from racer import *
from feedback import predict,request
def run():
    sim=Fleet()
    with open('recovery.csv','w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['seed','t','active','raw','est','lo','hi','vx','vy','vz','tilt','ux','uy','uz','ax','ay','az','dx','dy','dz','dt','err_y','err_z','gY','gZ','gvelY','gvelZ','w'])
        for seed,base,i,gate,v in [(63,1172000000,27,6,2.),(66,1174000000,47,4,1.5)]:
            sim.lib.set_gate_speed(C.c_double(v))
            w,a,p=components('refined',seed)
            state=torch.zeros(N,8,W)
            bias=torch.zeros(1,3)
            last=None
            def record(t,s,g,u,k,live,act):
                nonlocal state,bias,last
                if not live[i]:return
                x=sim.dump()
                state=observe_world(w,state,x)
                z=state[i,gate]
                if last is not None:bias=bias*.35+(s[i:i+1,7:10]-last[:,7:10]).clamp(-.18,.18)*.65
                last=physics(s[i:i+1],act[i:i+1],sim.lib)
                opening=x[i,17+6*gate:23+6*gate]
                if z[-2]<.5 and gate-k[i]>1:return
                raw=opening[0]+s[i,0] if opening[5] else None
                jj=max(0,min(int(gate-k[i]),1))
                aa,dt,err,grad=predict(w,a,sim.lib,s[i:i+1],g[i:i+1],u[i:i+1],p[i:i+1],bias)
                vals=[seed,t/10,int(k[i])+1,raw,z[0],state[i,max(0,gate-1),0],state[i,min(7,gate+1),0],
                        *s[i,7:10],s[i,4:6].norm(),*aa[0],*act[i],*(z[:3]-s[i,:3]),dt[0,jj],*err[0,jj],*z[1:5],z[7]]
                log.writerow([round(float(y),4) if y is not None else None for y in vals])
            control(sim,w,a,base,.12,starts(base),np.full(N,16),p,callback=record)
            print(seed,sim.meta[i],flush=True)
if __name__=='__main__':run()
