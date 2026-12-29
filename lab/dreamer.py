"""Adapt the upstream DreamerV3 JAX agent to the same Crazyflie race.

Requires the upstream source (pinned revision in README) at ./upstream.
We change the environment, residual action mapping, replay sampler and
use the policy mean for testing. The official model and losses are unchanged.
"""
import argparse, subprocess
from pilot import *
from course import *
sys.path.insert(0,str(Path('upstream').resolve()))
import elements, jax, ninjax as nj
from ruamel.yaml import YAML
from dreamerv3.agent import Agent
from embodied.jax import internal

B,T=16,32
GAIN=.22
class RacingDreamer(Agent):
    def policy(self,carry,obs,mode='train'):
        enc,dyn,dec,prev=carry
        first=obs['is_first']
        enc,_,tokens=self.enc(enc,obs,first,training=False,single=True)
        dyn,_,features=self.dyn.observe(dyn,tokens,prev,first,training=False,single=True)
        dist=self.pol(self.feat2tensor(features),bdims=1)['residual']
        act={'residual':dist.sample(nj.seed()) if mode=='train' else dist.pred()}
        return (enc,dyn,dec,act),act,{}

def make(seed,folder,cpu):
    cfgs=YAML(typ='safe').load(Path('upstream/dreamerv3/configs.yaml').read_text())
    cfg=elements.Config(cfgs['defaults']).update(cfgs['size1m'])
    scalar=elements.Space(np.float32,())
    binary=elements.Space(bool,(),0,2)
    obs=dict(is_first=binary,is_last=binary,is_terminal=binary,reward=scalar,state=elements.Space(np.float32,(D,)))
    action={'residual':elements.Space(np.float32,(3,),-1,1)}
    opt=dict(cfg.jax)
    opt.update(platform='cpu' if cpu else 'cuda',compute_dtype='float32' if cpu else 'bfloat16',
               prealloc=not cpu,precompile=False,profiler=False,transfer_guard=False)
    c=elements.Config(**cfg.agent,jax=opt,seed=seed,logdir=str(folder),batch_length=T,batch_size=B,
              report_length=T,replica=0,replicas=1,replay_context=0)
    c.save(folder/'config.yaml')
    model=RacingDreamer(obs,action,c)
    print('parameters',sum(p.size for k,p in model.params.items() if k.startswith(('dyn/','enc/','pol/','dec/','val/','rew/','con/'))),flush=True)
    print('devices',jax.devices(),flush=True)
    return model

def params(agent):
    return {k:agent.params[k] for k in agent.policy_keys}

def policy(agent,weights):
    return agent._init_policy(weights,agent._seeds(0,agent.policy_mirrored),N)

def update(agent,data,index):
    # Use the agent's own compiled optimizer and losses. Sampled sequences
    # are independent, so no recurrent state crosses a minibatch boundary.
    carry=agent.init_train(B)
    batch=internal.device_put(data,agent.train_sharded)
    batch['seed']=agent._seeds(index,agent.train_mirrored)
    _,_,metrics=agent.train(carry,batch)
    return metrics

class Replay:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        self.parts=[]
    def append(self,episode_batch):
        self.parts.append(episode_batch)
        self.flat={k:np.concatenate([v[k] for v in self.parts],axis=0) for k in episode_batch}
    def sample(self):
        n=len(self.flat['reward'])
        idx=self.rng.integers(0,n-T+1,B)[:,None]+np.arange(T)
        data={k:v[idx] for k,v in self.flat.items()}
        data['consec']=np.zeros((B,T),np.int32)
        data['stepid']=np.zeros((B,T,20),np.uint8)
        return data

@torch.no_grad()
def race(sim,world,teacher,agent,weights,base,first,span,speed,train=False):
    sim.lib.set_gate_speed(C.c_double(speed))
    h,k,u=reset(sim,base,.12,first,np.full(N,span) if np.isscalar(span) else span)
    carry=policy(agent,weights)
    live=torch.ones(N,dtype=torch.bool)
    reward=torch.zeros(N)
    rows=[]
    for t in range(201):
        x=sim.dump();s=x[:,:17]
        h=observe_world(world,h,x)
        g=pair(h,k);z=feature(g,s,u)
        obs={'state':z.numpy(),'reward':reward.numpy(),'is_first':np.full(N,t==0),
             'is_last':(~live).numpy(),'is_terminal':(~live).numpy()}
        seed=agent._seeds(base+t,agent.policy_mirrored)
        carry,act,_=agent._policy(weights,seed,carry,internal.device_put(obs,agent.policy_sharded),'train' if train else 'eval')
        residual=np.asarray(jax.device_get(act['residual']),dtype=np.float32)
        if train:rows.append(dict(obs,residual=residual))
        if not live.any() or t==200:break
        base_action=teacher(z)
        a=(base_action+GAIN*torch.tensor(residual)).clamp(-1,1)
        sim.advance(a,False)
        nk=torch.tensor(sim.meta[:,2]).long()
        if train:
            y=sim.dump()[:,:17]
            old=g[:,0,:3]-s[:,:3]
            new=world.step(g)[:,0,:3]-y[:,:3]
            cross=(new[:,0]<=0)&(old[:,0]>0)
            tau=(old[:,0]/(old[:,0]-new[:,0]).clamp_min(.01)).clamp(0,1)
            dist=(old[:,1:]+tau[:,None]*(new[:,1:]-old[:,1:])).norm(dim=1)
            toward=(old*((y[:,:3]-s[:,:3])/.1)).sum(1)/old.norm(dim=1).clamp_min(.15)
            reward=toward-.015*y[:,10:13].norm(dim=1)-.05*(a-u).square().sum(1)
            reward-=cross.float()*(5*dist.square()+20*F.softplus(14*(dist-.39))/14)
            reward-=6.*(a-base_action).square().sum(1)+F.softplus(5*(y[:,7]-4.6))*.21
            reward+=.14*(nk-k)
        live=torch.tensor(sim.meta[:,1]==0)
        k=nk;u=a
    if not train:return sim.meta.copy()
    data={k:np.stack([v[k] for v in rows],1) for k in rows[0]}
    # Include the first terminal observation exactly once for each lane.
    valid=np.ones_like(data['is_last'])
    valid[:,1:]=~data['is_last'][:,:-1]
    assert data['is_last'][valid].sum()==N
    return {k:a[valid] for k,a in data.items()}

def validate(sim,w,teacher,agent):
    first=np.random.default_rng(682).integers(16,51,N)
    def score(speed):
        m=race(sim,w,teacher,agent,params(agent),416000000,first,16,speed)
        return [int((m[:,1]==1).sum()),float(np.where(m[:,1]==1,m[:,3],22.).mean())]
    std,cost=score(0.)
    fast,hcost=score(2.)
    return std,fast,cost+.35*hcost

def run(args):
    start=time.time()
    torch.manual_seed(args.seed)
    folder=Path(('pilot-' if args.pilot else 'dreamer-')+str(args.seed)).resolve()
    folder.mkdir(exist_ok=True)
    teacher=actor().eval()
    with torch.no_grad():
        teacher.skip.bias[0]=.075
        teacher.skip.weight[0]=torch.tensor([-.11,-.1])
    agent=make(args.seed,folder,args.cpu)
    world=load_world(f'gate-320-{args.seed+100}.pt')
    sim=Fleet()
    rng=np.random.default_rng(args.seed);replay=Replay(args.seed)
    index=0;best=float('inf')
    if not args.test:
        with open(folder/'train.csv','w',newline='') as f:
            log=csv.writer(f);log.writerow(['round','decisions','updates','regular','fast','cost','loss','seconds'])
            for k in range(1 if args.pilot else 8):
                base=620000000+args.seed*30000000%400000000+k*1500000
                data=race(sim,world,teacher,agent,params(agent),base,rng.integers(12,52,N),rng.integers(0,17,N),[0.,0.,1.+k/12][k%3],True)
                replay.append(data)
                print('collection',k,len(data['reward']),time.time()-start,flush=True)
                for _ in range(args.updates):
                    metrics=update(agent,replay.sample(),index);index+=1
                    if index in [2,10] or not index%100:
                        print('training',index,round(time.time()-start,2),flush=True)
                jax.block_until_ready(agent.params)
                loss=float(metrics.get('loss/dyn',0))
                assert all(np.isfinite(x).all() for key,x in metrics.items() if key.startswith('loss/'))
                if k==0:
                    print('losses',{key:float(x) for key,x in metrics.items() if key.startswith('loss/') and np.ndim(x)==0},flush=True)
                std,fast,cost=validate(sim,world,teacher,agent)
                if cost<best:
                    np.savez(folder/'policy.npz',**jax.device_get(params(agent)))
                    best=cost
                row=[k+1,len(data['reward'])-N,index,std,fast,cost,loss,time.time()-start]
                log.writerow(row);f.flush();print('val',row,flush=True)
    if args.pilot:return
    if not args.test and not args.both:return
    weights=internal.device_put(dict(np.load(folder/'policy.npz',allow_pickle=False)),agent.policy_mirrored)
    with open(folder/'scores.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(HEADER)
        for speed,span in CONDITIONS:
            for base in BASES:
                race(sim,world,teacher,agent,weights,base,starts(base),span,speed)
                emit(wr,sim,'dreamer',args.seed,base,speed,span)
            f.flush();print('test',speed,span,time.time()-start,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=62)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--both',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--updates',type=int,default=384)
    run(parser.parse_args())
