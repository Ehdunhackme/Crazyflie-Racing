"""Clipped PPO trainer. Each simulator uses a separate MuJoCo data object."""
import ctypes as C, json, os, sys, time, csv, shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

class Fleet:
    def __init__(self,n=128):
        self.n=n
        lib=Path(os.environ.get("RACE_DLL","race.dll")).resolve()
        if os.name=="nt":
            import mujoco
            self.paths=[os.add_dll_directory(str(Path(mujoco.__file__).parent))]
            if shutil.which("g++"): self.paths.append(os.add_dll_directory(str(Path(shutil.which("g++")).parent)))
        self.lib=C.CDLL(str(lib))
        self.obs=np.zeros((n,22),np.float32)
        self.meta=np.zeros((n,6),np.float32)
        w=np.array(json.loads(Path('liftlab.json').read_text())['weights'],np.float64)
        assert self.lib.init_sim(n,1,C.c_void_p(w.ctypes.data))
    def gust(self,accel,start=-1.):
        self.lib.set_gust(C.c_double(accel),C.c_double(start))
    def reset(self,seed,level):
        self.lib.begin_batch(C.c_void_p(self.obs.ctypes.data),seed,C.c_double(level))
        return torch.from_numpy(self.obs)
    def advance(self,a,auto=True,speed=0.):
        assert a.dtype==torch.float32 and a.shape==(self.n,3) and a.is_contiguous()
        self.lib.batch(C.c_void_p(a.data_ptr()),C.c_void_p(self.obs.ctypes.data),C.c_void_p(self.meta.ctypes.data),int(auto),C.c_double(speed))
        return torch.from_numpy(self.obs)
    def record(self,i):
        d=np.zeros(49)
        self.lib.record(i,C.c_void_p(d.ctypes.data))
        return d

def mlp(out,scale):
    net=nn.Sequential(nn.Linear(22,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,out))
    for m in net:
        if isinstance(m,nn.Linear):
            nn.init.orthogonal_(m.weight,gain=1.414)
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight,gain=scale)
    return net

@torch.no_grad()
def evaluate(sim,actor,seed,diff=1.,speed=0.,save=False):
    s=sim.reset(seed,diff)
    traces=[[sim.record(i)] for i in range(sim.n)] if save else None
    for _ in range(200):
        actions=actor(s) if not speed else torch.zeros(sim.n,3)
        s=sim.advance(actions,False,speed)
        if save:
            for i,rows in enumerate(traces):
                if not rows[-1][16]:rows.append(sim.record(i))
        if np.all(sim.meta[:,1]):break
    return sim.meta.copy(),traces

def train(total,seed):
    robust='--gust' in sys.argv
    prefix='gust-' if robust else ''
    torch.manual_seed(seed)
    n,T=128,80
    sim=Fleet(n)
    actor,critic=mlp(3,.02),mlp(1,1.)
    opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.001,eps=1e-5)
    S=torch.zeros(T,n,22);A=torch.zeros(T,n,3);V=torch.zeros(T,n);R=V.clone();M=V.clone();L=V.clone();adv=V.clone()
    x=sim.reset(seed*100000,.1);episodes=0;start=time.perf_counter()
    best=-1;history=[]
    def save(name):
        torch.save(actor.state_dict(),name+'.pt')
    if robust:
        checkpoint=torch.load("resume.pt",map_location="cpu",weights_only=True)
        actor.load_state_dict(checkpoint["actor"])
        critic.load_state_dict(checkpoint["critic"])
        sim.gust(7.)
        x=sim.reset(seed*100000,1.)
    first=1
    recovery=Path(prefix+'resume.pt')
    if recovery.exists() and '--resume' in sys.argv:
        state=torch.load(recovery,map_location='cpu',weights_only=True)
        assert state['total']==total and state['seed']==seed
        actor.load_state_dict(state['actor']);critic.load_state_dict(state['critic'])
        opt.load_state_dict(state['opt']);torch.set_rng_state(state['rng'])
        first=state['it']+1;episodes=state['episodes'];best=state['best']
        start-=state['elapsed'];x=sim.reset(seed*100000+first-1,state['diff'])
    elif not robust:save('random')
    with open(prefix+'progress.csv','a' if first>1 else 'w',newline='') as f:
        wr=csv.writer(f)
        if first==1:wr.writerow(['update','transitions','episodes','difficulty','train_gates','val_gates','val_finish','val_time','std','wall_s'])
        for it in range(first,total+1):
            diff=min(1.,.07+.93*it/(total*.58))
            if robust:diff=1.
            sim.lib.set_level(C.c_double(diff))
            sd=.46-.32*it/total
            opt.param_groups[0]['lr']=.00115*(1-.82*it/total)
            if robust:
                sd=.21-.11*it/total
                opt.param_groups[0]['lr']=.00038*(1-.75*it/total)
            finishes=[]
            with torch.no_grad():
                for j in range(T):
                    S[j].copy_(x)
                    mu=actor(x);eps=torch.randn_like(mu)
                    A[j]=mu+sd*eps
                    V[j]=critic(x).squeeze(1)
                    L[j]=-.5*eps.square().sum(-1)
                    x=sim.advance(A[j])
                    R[j]=torch.from_numpy(sim.meta[:,0])
                    M[j]=torch.from_numpy(sim.meta[:,1]==0)
                    finishes.extend(sim.meta[sim.meta[:,1]>0,2].tolist())
                episodes+=len(finishes)
                val=critic(x).squeeze(1)
                gae=0.
                for j in reversed(range(T)):
                    gae=R[j]+.99*M[j]*val-V[j]+.99*.94*M[j]*gae
                    adv[j]=gae
                    val=V[j]
                ret=(adv+V).flatten()
                norm=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            for epoch in range(4):
                for idx in torch.randperm(n*T).split(1024):
                    s=S.view(-1,22)[idx]
                    l=-.5*((actor(s)-A.view(-1,3)[idx])/sd).square().sum(-1)
                    ratio=(l-L.flatten()[idx]).exp()
                    gain=torch.minimum(norm[idx]*ratio,norm[idx]*ratio.clamp(.8,1.2))
                    loss=-gain.mean()+.25*(critic(s).squeeze(1)-ret[idx]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(),.6)
                    nn.utils.clip_grad_norm_(critic.parameters(),1.5)
                    opt.step()
            history.extend(finishes)
            if it==1 or it%10==0 or it==total:
                if robust:
                    group=[]
                    for accel in (0.,-6.,6.):
                        sim.gust(accel,3.)
                        group.append(evaluate(sim,actor,840838)[0])
                    result=np.concatenate(group)
                    sim.gust(7.)
                else:result,_=evaluate(sim,actor,840838)
                goals=result[:,2].mean();passed=result[:,1]==1
                rate=passed.mean()
                elapsed=result[passed,3].mean() if passed.any() else 20.
                score=goals+rate-.012*elapsed
                if score>best:
                    best=score;save(prefix+'best')
                    Path(prefix+'best.json').write_text(json.dumps(dict(seed=seed,update=it,steps=n*T*it,episodes=episodes,score=float(score))))
                if it in (10,50,100,total):save(prefix+'update'+str(it))
                line=[it,it*T*n,episodes,round(diff,3),round(float(np.mean(history)),3),round(float(goals),3),round(float(rate),4),round(float(elapsed),3),round(sd,3),round(time.perf_counter()-start,1)]
                wr.writerow(line);f.flush();print(*line,flush=True)
                torch.save(dict(it=it,seed=seed,total=total,actor=actor.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),episodes=episodes,best=float(best),diff=diff,elapsed=time.perf_counter()-start),'resume.tmp')
                os.replace('resume.tmp',recovery)
                history=[];x=sim.reset(seed*100000+it,diff)
if __name__=='__main__':
    train(int(sys.argv[1]) if len(sys.argv)>1 else 260,31 if '--gust' in sys.argv else 19)
