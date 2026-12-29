"""DiffDreamer adaptation. Closed-loop MuJoCo replay and coupled imagination."""
from pilot import *
import copy
GAMMA=.99
def critic():
    return nn.Sequential(nn.Linear(D,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))
@torch.no_grad()
def returns(history,target):
    s,g,u,valid,r,keep=map(torch.stack,zip(*history))
    z=feature(g.flatten(0,1),s.flatten(0,1),u.flatten(0,1))
    next_v=target(z).reshape_as(r)
    # Gate events only. No progress, steering cost, or estimated time in the critic.
    ret=torch.zeros_like(r)
    ret[-1]=r[-1]
    for t in reversed(range(len(r)-1)):
        ret[t]=r[t]+GAMMA*keep[t]*(.05*next_v[t+1]+.95*ret[t+1])
    return s[valid],g[valid],u[valid],ret[valid]
def joint(sim,world,net,value,s,g,u,teacher=None,horizon=8):
    motion=0.;event=0.;alive=s.new_ones(len(s))
    for j in range(horizon):
        inputs=feature(g.detach(),s,u)
        cmd=net(inputs)
        a=(cmd+.03*torch.randn_like(u)).clamp(-1,1)
        y=physics(s,a,sim.lib)
        # Gate motion in inertial coordinates does not depend on thrust.
        # The same action advances the ego-relative latent via the new pose.
        gp=world.step(g)
        old=g[:,0,:3]-s[:,:3]
        new=gp[:,0,:3]-y[:,:3]
        cross=(new[:,0]<=0)&(old[:,0]>0)
        tau=(old[:,0]/(old[:,0]-new[:,0]).clamp_min(.01)).clamp(0,1)
        dist=(old[:,1:]+tau[:,None]*(new[:,1:]-old[:,1:])).norm(dim=1)
        # Smooth terms are directly differentiated. Credit a crossing only via V.
        toward=(old.detach()*((y[:,:3]-s[:,:3])/.1)).sum(1)/old.detach().norm(dim=1).clamp_min(.15)
        smooth=toward-.015*y[:,10:13].norm(dim=1)-.05*(a-u).square().sum(1)
        smooth-=cross.float()*(5*dist.square()+20*F.softplus(14*(dist-.39))/14)
        if teacher is not None:
            # Stay near demonstrated states. Saturate the incentive to accelerate on straights.
            delta=cmd-teacher(inputs)
            smooth-=6.*delta.square().sum(1)+F.softplus(5*(y[:,7]-4.6))*.21
        motion=motion+(alive*smooth).mean()*(GAMMA**j)
        shift=cat(gp[:,1:2].flatten(1),gp[:,1:2].flatten(1)*0).view_as(g)
        g=torch.where(cross[:,None,None],shift,gp)
        valid=(g[:,0,-2]>0)&(~cross|(dist<=.65))
        alive=alive*valid.float()
        v=value(feature(g,y,a)).squeeze(-1)
        event=event+(alive*v).mean()*(GAMMA**j)
        u=a;s=y
    return -motion/horizon,-event/horizon
@torch.no_grad()
def validate(sim,world,net):
    rng=np.random.default_rng(682)
    m,_=fly(sim,world,net,416000000,.12,rng.integers(16,51,N),np.full(N,16))
    ok=m[:,1]==1
    return [int(ok.sum()),float(m[:,2].mean()),float(m[ok,3].mean()),float(np.where(ok,m[:,3],22.).mean())]
def train(seed=62,rounds=8,steps=7):
    ratio=float(os.getenv("EVENT_TARGET","0"))
    mode=os.getenv("PATHWAY","flight")
    assert mode in ("flight","motion","critic")
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    sim=Fleet();world=load_world(weights(seed if 62<=seed<=66 else 62))
    net=actor()
    # Validation-tuned geometry shortcut inherited from the initial controller.
    with torch.no_grad():
        net.skip.bias[0]=.075
        net.skip.weight[0]=torch.tensor([-.11,-.1])
    teacher=copy.deepcopy(net).requires_grad_(False);v=critic()
    target=copy.deepcopy(v).requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=.000105)
    vc=torch.optim.Adam(v.parameters(),lr=.002)
    folder=Path(('width/' if H==96 else '')+f'{mode}-{seed}');folder.mkdir(exist_ok=True,parents=True)
    if ratio:
        assert mode=='flight' and 0 < ratio <= 1.0
        folder=folder.parent/f'weighted-{ratio:g}'/folder.name
        folder.mkdir(exist_ok=True,parents=True)
    start=time.time()
    pool=[];best=1e5
    with open(folder/'train.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['round','decisions','critic_mse','physics_norm','event_norm','finished','gates','seconds','cost','fast_finished','fast_gates','fast_time','fast_cost','objective','wall']+(['weight','relative_event_norm'] if ratio else []))
        print('warm start',validate(sim,world,net),flush=True)
        for k in range(rounds):
            sim.lib.set_gate_speed(C.c_double([0.,0.,1.+k/12][k%3]))
            _,history=fly(sim,world,net,620000000+seed*30000000%400000000+k*1500000,.12,rng.integers(12,52,N),rng.integers(0,17,N),.08,True)
            pool=(pool+[history])[-4:]
            s,g,u,r=[torch.cat(items) for items in zip(*[returns(h,target) for h in pool])]
            x=feature(g,s,u)
            v.requires_grad_(True)
            for j in range(120 if not k else 50):
                idx=torch.randint(len(s),(384,))
                loss=(v(x[idx]).flatten()-r[idx]).square().mean()
                vc.zero_grad();loss.backward();nn.utils.clip_grad_norm_(v.parameters(),3);vc.step()
            with torch.no_grad():
                for p,q in zip(target.parameters(),v.parameters()):p.lerp_(q,.55 if k else 1.)
            v.requires_grad_(False)
            valid=torch.where((g[:,0,-2]>0)&(g[:,0,0]>s[:,0]))[0]
            for i in range(steps):
                idx=valid[torch.randint(len(valid),(96,))]
                motion,event=joint(sim,world,net,v,s[idx],g[idx],u[idx],teacher)
                if i==0:
                    def norm(term):
                        grad=torch.autograd.grad(term,tuple(p for p in net.parameters() if p.requires_grad),retain_graph=True)
                        return sum(z.square().sum() for z in grad).sqrt().item()
                    a,b=norm(motion),norm(event)
                    assert min(a,b)>1e-8 and np.isfinite(a+b)
                    # Stop-gradient weight. Use the first minibatch of each round
                    # for a stable scale over the seven subsequent actor updates.
                    beta=float(np.clip(ratio*a/b,.14,12.)) if ratio else .14
                total=motion+beta*event if mode=="flight" else motion if mode=="motion" else .14*event
                opt.param_groups[0]["lr"]=.000145*(1-.85*k/rounds)
                opt.zero_grad();total.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
            sim.lib.set_gate_speed(C.c_double(0.))
            val=validate(sim,world,net)
            sim.lib.set_gate_speed(C.c_double(2.0))
            fast=validate(sim,world,net)
            sim.lib.set_gate_speed(C.c_double(0.))
            cost=val[-1]+.35*fast[-1]
            if cost<best:
                best=cost;torch.save(net.state_dict(),folder/'actor.pt')
            row=[k+1,int(sum(h[3].sum() for h in history)),loss.item(),a,b,*val,*fast,cost,time.time()-start]
            if ratio:row.extend([beta,beta*b/a])
            wr.writerow(row);f.flush();print([round(z,4) for z in row],flush=True)
        torch.save(net.state_dict(),folder/'last.pt')
        torch.save(v.state_dict(),folder/'critic.pt')
if __name__=='__main__':train(*map(int,sys.argv[1:]))
