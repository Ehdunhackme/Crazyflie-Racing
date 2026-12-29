"""Classical transverse linear MPC. A speed servo sets the forward reference.
Gate forecasts are exactly the same frozen 320-unit observer as fit.py.
"""
from pilot import *
HORIZON=24
DT=.1

def step_response(t,lag,drag):
    # Position change after a unit step acceleration, including first-order lag.
    # v' = a - drag*v, lag*a' = command-a.
    t=np.maximum(t,0.)
    decay=-np.expm1(-drag*t)/drag
    short=-np.expm1(-t/lag)*lag
    initial=(decay-short)/(1/lag-drag)
    return (t-decay)/drag-initial,decay,initial

class Planner:
    def __init__(self,speed=3.8,effort=.001,look=.32,lag=.115,bend=.0):
        self.speed=speed;self.effort=effort;self.look=look;self.bend=bend
        self.lag=np.array([lag,.024],np.float32)[None,None,:]
        self.drag=.18
        self.offset=np.arange(HORIZON+1,dtype=np.float32)*DT
        self.warm=np.zeros((N,2,HORIZON),np.float32)
    def __call__(self,g,s,u):
        current=s[:,None,:3]
        p=g[:,:,:3]-current
        seen=g[:,:,-2]>0
        dx=np.where(seen,p[:,:,0],np.array([2.4,5.4],np.float32))
        w=g[:,:,7].clip(min=.1)
        separation=np.linalg.norm(p[:,1,1:]-p[:,0,1:],axis=1)*seen[:,1]
        cruise=self.speed-self.bend*np.clip(separation-1.,0.,2.)
        v0=s[:,7].clip(.05)
        # Estimate forward arrival times under bounded acceleration to cruise.
        a=np.where(cruise>=v0,4.5,-4.5).astype(np.float32)
        tc=(cruise-v0)/a
        ramp=.5*(v0+cruise)*tc
        t=np.where(dx>=ramp[:,None],tc[:,None]+(dx-ramp[:,None])/cruise[:,None],
                   2*dx/(v0[:,None]+np.sqrt(np.maximum(.01,v0[:,None]**2+2*a[:,None]*dx))))
        t=t.clip(.02,HORIZON*DT)
        z=w*t
        target=p[:,:,1:]+g[:,:,5:7]*(np.cos(z)-1)[:,:,None]+g[:,:,3:5]*(np.sin(z)/w)[:,:,None]
        a0,b,c,d=s[:,3:7].T
        thrust=(s[:,13:17]**2).sum(1)/.027
        acc=np.stack([2*(c*d-a0*b)*thrust,(1-2*(b*b+c*c))*thrust-9.81],1)
        _,decay,initial=step_response(t[:,:,None],self.lag,self.drag)
        rhs=target-decay*s[:,None,8:10]-initial*acc[:,None,:]
        step=step_response(t[:,:,None,None]-self.offset,self.lag[:,:,:,None],self.drag)[0]
        # Each control's effect is the difference of two shifted step responses.
        M=step[:,:,:,:-1]-step[:,:,:,1:]
        limits=np.array([6.0,6.0],np.float32)
        M*=limits[None,None,:,None]
        weight=seen.astype(np.float32)
        weight[:,1]*=self.look
        # Solve two box-constrained quadratic programs with accelerated projected gradients.
        lam=self.effort
        smooth=.35*lam
        lipschitz=(weight[:,:,None]*(M*M).sum(3)).sum(1)+lam+4*smooth
        x=self.warm
        q=x
        for i in range(24):
            residual=(np.einsum('ngah,nah->nga',M,q)-rhs)*weight[:,:,None]
            grad=np.einsum('ngah,nga->nah',M,residual)+lam*q
            change=q[:,:,1:]-q[:,:,:-1]
            grad[:,:,1:]+=smooth*change
            grad[:,:,:-1]-=smooth*change
            grad[:,:,0]+=smooth*(q[:,:,0]-u[:,1:])
            new=np.clip(q-grad/lipschitz[:,:,None],-1.,1.)
            q=new+(i/(i+3.))*(new-x)
            x=new
        self.warm=np.concatenate([x[:,:,1:],x[:,:,-1:]*0],2)
        vz=x[:,1,0]
        # Thrust changes couple lateral and vertical control in the simulator.
        scale=9.81/np.maximum(6.,9.81+6*vz)
        vx=((cruise-v0)*4.4+(.155+.016*v0)*v0)/5.886
        return np.clip(np.stack([vx*scale,x[:,0,0]*scale,vz],1),-1,1).astype(np.float32)

@torch.no_grad()
def fly_mpc(sim,w,base,first,speed,pars,span=16):
    sim.lib.set_gate_speed(C.c_double(speed))
    h,k,u=reset(sim,base,.12,first,np.full(N,span))
    solver=Planner(*pars)
    for _ in range(200):
        x=sim.dump()
        h=observe_world(w,h,x)
        cmd=solver(pair(h,k).numpy(),x[:,:17].numpy(),u.numpy())
        u=torch.tensor(cmd).contiguous()
        sim.advance(u,False)
        if sim.meta[:,1].all():break
        k=torch.tensor(sim.meta[:,2]).long()
    return sim.meta.copy()

def select(sim,w,grid):
    first=np.random.default_rng(682).integers(16,51,N)
    with open('mpc-validation.csv','w',newline='') as stream:
        log=csv.writer(stream)
        log.writerow(['speed','effort','look','lag','bend','standard','fast','objective','time'])
        for params in grid:
            outputs=[fly_mpc(sim,w,416000000,first,s,params) for s in (0.,2.)]
            cost,fast=[np.where(m[:,1]==1,m[:,3],22.).mean() for m in outputs]
            ok=[int((m[:,1]==1).sum()) for m in outputs]
            row=[*params,*ok,float(cost+.35*fast),float(outputs[0][outputs[0][:,1]==1,3].mean()) if ok[0] else None]
            log.writerow(row);stream.flush();print(row,flush=True)
def evaluate(sim,w):
    best=min(csv.DictReader(open('mpc-validation.csv')),key=lambda z:float(z['objective']))
    pars=[float(best[key]) for key in ['speed','effort','look','lag','bend']]
    with open('mpc.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['mode','seed','course','speed','gap','start','result','gates','time'])
        for speed in [0.,1.,1.5,2.]:
            for base in [1870000000,1890000000]:
                first=np.random.default_rng(base).integers(18,45,N)
                m=fly_mpc(sim,w,base,first,speed,pars)
                for i,z in enumerate(m):
                    wr.writerow(['mpc',0,base+i*7211,speed,16,first[i],int(z[1]),int(z[2]),round(float(z[3]),4)])
if __name__=='__main__':
    sim=Fleet();w=load_world()
    if '--eval' in sys.argv:evaluate(sim,w)
    else:
        grid=[(v,.001,.32,.115,0.) for v in (3.2,3.4,3.6,3.8,4.,4.4)]
        grid.extend((v,.001,look,lag,bend) for v in (3.65,3.85,4.05)
                    for look,lag,bend in ((.21,.1,.38),(.46,.11,.42),(.32,.115,.65),(.25,.14,.45)))
        select(sim,w,grid)
