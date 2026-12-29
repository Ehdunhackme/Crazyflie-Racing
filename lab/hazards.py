"""Why did these validation races stop? Read-only, after the command."""
from racer import *
from collections import defaultdict

def run(mode,seed):
    sim=Fleet();sim.lib.set_gate_speed(C.c_double(2.))
    w,net,p=components(mode,seed,original=True)
    with open(f'preview/limits-{mode}-{seed}.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['base','lane','span','failed','gates','stage','time','x','y','z','tilt','vx','vy','vz','rx','ry','ax','ay','az','age','seen','angle1','angle2'])
        for span in (16,20):
            for base in [1140000000,1142000000,1144000000,1146000000]:
                seq=[]
                def obs(t,s,g,u,k,live,a):
                    nearby=physics(s,a,sim.lib)
                    future=physics(nearby,a*torch.tensor([.35,.35,1.]),sim.lib)
                    m=torch.cat((s[:,:3],s[:,4:6].norm(dim=1,keepdim=True),s[:,7:12],a,
                          g[:,0,-1:],g[:,0,-2:-1],nearby[:,4:6].norm(dim=1,keepdim=True),future[:,4:6].norm(dim=1,keepdim=True)),1)
                    seq.append(m.numpy().round(5))
                r,_=race(sim,w,net,base,.12,starts(base),np.full(N,span),p,obs)
                table=np.stack(seq)
                for i,z in enumerate(r):
                    end=min(len(table)-1,int(np.ceil(z[3]*10.-1.e-4)))
                    # Keep the last second around a boundary violation or missed plane.
                    if z[1]==1:
                        j=table[:end,i,3].argmax()
                        wr.writerow([base,i,span,int(z[1]),int(z[2]),j,z[3],*table[j,i]])
                    else:
                        for j in range(max(0,end-9),end+1):
                            wr.writerow([base,i,span,int(z[1]),int(z[2]),j,z[3],*table[j,i]])
                f.flush()

if __name__=='__main__':run('refined',62)
