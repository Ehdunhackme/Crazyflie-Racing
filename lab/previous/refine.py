"""One receding-horizon, damped least-squares correction in the frozen world model.
No simulator transition, true future gate position or new camera data enters plan().
"""
from pilot import *
from mpc import step_response

@torch.no_grad()
def plan(world,net,lib,s,g,u,steps=14):
    # Nominal closed loop. Record both predicted gate crossings, if reached.
    n=len(s)
    which=torch.zeros(n,dtype=torch.long)
    time=torch.zeros(n,2)
    offset=torch.zeros(n,2,2)
    slope=torch.zeros(n,2,2)
    path=[]
    for j in range(steps):
        a=net(feature(g,s,u)).clamp(-1,1)
        path.append(a)
        y=physics(s,a,lib)
        gp=world.step(g)
        old=g[:,0,:3]-s[:,:3]
        new=gp[:,0,:3]-y[:,:3]
        cross=(old[:,0]>0)&(new[:,0]<=0)&(g[:,0,-2]>.5)
        alpha=(old[:,0]/(old[:,0]-new[:,0]).clamp_min(.01)).clamp(0,1)
        e=old[:,1:]+alpha[:,None]*(new[:,1:]-old[:,1:])
        # de/d(delta x) is the relative crossing slope for a forward perturbation.
        de=(new[:,1:]-old[:,1:])/(old[:,0:1]-new[:,0:1]).clamp_min(.15)
        for idx in (0,1):
            hit=cross&(which==idx)
            time[:,idx]=torch.where(hit,(j+alpha)*.1,time[:,idx])
            offset[:,idx]=torch.where(hit[:,None],e,offset[:,idx])
            slope[:,idx]=torch.where(hit[:,None],de,slope[:,idx])
        which=which+cross.long()
        gp=torch.where(cross[:,None,None],torch.cat((gp[:,1:],torch.zeros_like(gp[:,1:])),1),gp)
        s,g,u=y,gp,a
    return torch.stack(path,1).numpy(),time.numpy(),offset.numpy(),slope.numpy()

def refine(plan_out,gain=1.,damping=.06,forward=.0,second=.35,edge=.0):
    path,time,offset,slope=plan_out
    n,H,_=path.shape
    # Sensitivity of lateral and vertical position to each of H controls.
    remaining=time[:,:,None,None]-.1*np.arange(H+1)[None,None,:,None]
    response=step_response(remaining,np.array([.115,.024]),.18)[0]
    M=6.*(response[:,:,:-1]-response[:,:,1:])
    A=np.zeros((n,2,2,H,3))
    A[:,:,0,:,1]=M[:,:,:,0]
    A[:,:,1,:,2]=M[:,:,:,1]
    A[:,:,:,:,0]=forward*slope[:,:,:,None]*M[:,:,None,:,0]
    A=A.reshape(n,4,3*H)
    # Solve a regularized four-output least squares problem via its dual.
    weight=np.repeat([1.,second],2)
    error=offset*np.maximum(0.,1-edge/np.maximum(1e-6,np.linalg.norm(offset,axis=2,keepdims=True)))
    rhs=error.reshape(n,4,1)
    dual=A@A.transpose(0,2,1)+np.diag(damping/np.maximum(.0001,weight))
    correction=(A[:,:,:3].transpose(0,2,1)@np.linalg.solve(dual,rhs)).squeeze(-1)
    correction[:,0]*=forward
    return torch.tensor(np.clip(path[:,0]+gain*correction.clip(-.35,.35),-1,1),dtype=torch.float32).contiguous()

@torch.no_grad()
def run(sim,w,net,base,speed,first,gap,config):
    sim.lib.set_gate_speed(C.c_double(speed))
    h,k,u=reset(sim,base,.12,first,np.full(N,gap))
    for _ in range(200):
        x=sim.dump()
        h=observe_world(w,h,x)
        p=plan(w,net,sim.lib,x[:,:17],pair(h,k),u)
        u=refine(p,*config)
        sim.advance(u,False)
        k=torch.tensor(sim.meta[:,2]).long()
        if sim.meta[:,1].all():break
    return sim.meta.copy()

def pilot():
    sim=Fleet();w=load_world();net=load_actor('flight-51/actor.pt')
    first=np.random.default_rng(682).integers(16,51,N)
    cases=[(0.,.06,0.,.35,0.),(1.,.06,0.,.35,0.),(1.,.06,.6,.35,0.),(1.,.02,.6,.35,0.),(1.5,.06,0.,.35,0.),(1.,.06,.6,.35,.12)]
    with open('refine-pilot.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['gain','damping','forward','second','edge','finishes','gates','time','elapsed'])
        for cfg in cases:
            elapsed=time.time();m=run(sim,w,net,416000000,2.,first,16,cfg)
            row=[*cfg,int((m[:,1]==1).sum()),float(m[:,2].mean()),float(m[m[:,1]==1,3].mean()),time.time()-elapsed]
            writer.writerow(row);f.flush();print(row,flush=True)
if __name__=='__main__':pilot()
