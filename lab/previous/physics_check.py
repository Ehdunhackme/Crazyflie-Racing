"""Teacher-forced comparison of nominal open-loop motion with randomized MuJoCo."""
from pilot import *
@torch.no_grad()
def check():
    sim=Fleet(); w=load_world(); net=load_actor(sys.argv[1] if len(sys.argv)>1 else 'flight-62/actor.pt')
    starts=np.random.default_rng(682).integers(16,51,N)
    sim.lib.set_gate_speed(C.c_double(2.))
    states=[];commands=[];alive=[]
    def log(t,s,g,u,k,live):
        states.append(s)
        commands.append(u)
        alive.append(live)
    fly(sim,w,net,416000000,.12,starts,np.full(N,16),callback=log)
    full=torch.stack(states)
    act=torch.stack(commands)
    source=torch.stack(alive)
    with open('physics-check.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['tick','horizon','count','position','x','y','z','velocity','attitude','rpm'])
        for start in [0,10,20,30,40,50,60]:
            state=full[start]
            for t in range(1,15):
                cmd=act[start+t]
                state=physics(state,cmd,sim.lib)
                keep=source[start+t]
                error=state[keep]-full[start+t,keep]
                avg=error[:,:3].norm(dim=1).mean()
                writer.writerow([start,t,int(keep.sum()),float(avg),*error[:,:3].mean(0).tolist(),
                    float(error[:,7:10].norm(dim=1).mean()),float(error[:,3:7].norm(dim=1).mean()),float(error[:,13:].norm(dim=1).mean())])
                if t in (1,5,10,14) and start in (0,30):print(start,t,round(float(avg),4),error[:,:3].mean(0).numpy().round(3))
if __name__=='__main__':check()
