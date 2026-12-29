"""Clipped PPO control with the same frozen observer, actor and curriculum as fit.py.
Uses fresh transitions only. Each step optimizes the recorded movement score
and gate events with GAE, without differentiating the nominal dynamics.
"""
from fit import *
STD=.08
@torch.no_grad()
def collect(sim,world,net,value,teacher,base,first,span):
    h,k,u=reset(sim,base,.12,first,span)
    live=torch.ones(N,dtype=torch.bool)
    hist=[]
    for _ in range(200):
        x=sim.dump()
        h=observe_world(world,h,x)
        s=x[:,:17]
        g=pair(h,k)
        inputs=feature(g,s,u)
        mu=net(inputs)
        raw=mu+STD*torch.randn_like(mu)
        a=raw.clamp(-1,1)
        sim.advance(a,False)
        new_k=torch.tensor(sim.meta[:,2]).long()
        alive=torch.tensor(sim.meta[:,1]==0)
        y=sim.dump()[:,:17]
        # Same shaping terms as fit.joint, using logged vehicle states.
        old=g[:,0,:3]-s[:,:3]
        new=world.step(g)[:,0,:3]-y[:,:3]
        cross=(new[:,0]<=0)&(old[:,0]>0)
        tau=(old[:,0]/(old[:,0]-new[:,0]).clamp_min(.01)).clamp(0,1)
        dist=(old[:,1:]+tau[:,None]*(new[:,1:]-old[:,1:])).norm(dim=1)
        toward=(old*((y[:,:3]-s[:,:3])/.1)).sum(1)/old.norm(dim=1).clamp_min(.15)
        smooth=toward-.015*y[:,10:13].norm(dim=1)-.05*(a-u).square().sum(1)
        smooth-=cross.float()*(5*dist.square()+20*F.softplus(14*(dist-.39))/14)
        smooth-=6.*(a-teacher(inputs)).square().sum(1)+F.softplus(5*(y[:,7]-4.6))*.21
        reward=smooth+.14*(new_k-k)
        hist.append((inputs,raw,mu,reward,value(inputs).flatten(),live,alive))
        live=alive;k=new_k;u=a
        if not live.any():break
    z,raw,mu,r,v,valid,alive=map(torch.stack,zip(*hist))
    adv=torch.zeros_like(r)
    last=next_v=torch.zeros(N)
    for t in reversed(range(len(hist))):
        delta=r[t]+GAMMA*alive[t]*next_v-v[t]
        last=delta+GAMMA*.95*alive[t]*last
        adv[t]=last;next_v=v[t]
    ret=(v+adv)[valid]
    adv=adv[valid]
    return z[valid],raw[valid],mu[valid],ret,(adv-adv.mean())/adv.std().clamp_min(1e-6)

def train_ppo(seed):
    start=time.time()
    folder=Path(f'ppo-{seed}');folder.mkdir(exist_ok=True)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    sim=Fleet();world=load_world(weights(seed))
    net=actor()
    with torch.no_grad():
        net.skip.bias[0]=.075;net.skip.weight[0]=torch.tensor([-.11,-.1])
    teacher=copy.deepcopy(net).requires_grad_(False)
    v=critic()
    actor_opt=torch.optim.Adam(net.parameters(),lr=5e-5)
    critic_opt=torch.optim.Adam(v.parameters(),lr=.002)
    best=1e9
    with open(folder/'train.csv','w',newline='') as stream:
        log=csv.writer(stream)
        log.writerow(['round','decisions','approx_kl','critic_mse','finished','gates','seconds','cost','fast_finished','fast_gates','fast_time','fast_cost','objective','wall'])
        for k in range(8):
            sim.lib.set_gate_speed(C.c_double([0.,0.,1.+k/12][k%3]))
            z,raw,mu,ret,adv=collect(sim,world,net,v,teacher,620000000+seed*30000000%400000000+k*1500000,
                                     rng.integers(12,52,N),rng.integers(0,17,N))
            actor_opt.param_groups[0]['lr']=5e-5*(1-.85*k/8)
            for epoch in range(4):
                for idx in torch.randperm(len(z)).split(512):
                    pred=net(z[idx])
                    dlog=((raw[idx]-mu[idx]).square()-(raw[idx]-pred).square()).sum(1)/ (2*STD**2)
                    ratio=dlog.exp()
                    loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                    actor_opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);actor_opt.step()
                    mse=F.mse_loss(v(z[idx]).flatten(),ret[idx])
                    critic_opt.zero_grad();mse.backward();nn.utils.clip_grad_norm_(v.parameters(),3);critic_opt.step()
                with torch.no_grad():kl=((net(z)-mu).square().sum(1)/(2*STD**2)).mean().item()
                if kl>.02:break
            sim.lib.set_gate_speed(C.c_double(0.));val=validate(sim,world,net)
            sim.lib.set_gate_speed(C.c_double(2.));fast=validate(sim,world,net)
            cost=val[-1]+.35*fast[-1]
            if cost<best:
                best=cost;torch.save(net.state_dict(),folder/'actor.pt')
            log.writerow([k+1,len(z),kl,mse.item(),*val,*fast,cost,time.time()-start]);stream.flush()
        torch.save(net.state_dict(),folder/'last.pt')
        print(seed,best,flush=True)
if __name__=='__main__':train_ppo(int(sys.argv[1]))
