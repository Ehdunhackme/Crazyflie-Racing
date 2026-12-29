"""Joint recurrent gate state and explicit rigid-body state. CPU only."""
from world import *
from replay import bootstrap
N=128
class Transition(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,lib):
        x=x.contiguous()
        assert x.dtype==torch.float32 and x.shape[1]==20 and x.device.type=='cpu'
        y=x.new_empty((len(x),17))
        jac=x.new_empty((len(x),20,17)) if ctx.needs_input_grad[0] else None
        lib.dynamics(len(x),C.c_void_p(x.data_ptr()),C.c_void_p(y.data_ptr()),C.c_void_p(jac.data_ptr()) if jac is not None else None)
        if jac is not None:ctx.save_for_backward(jac)
        return y
    @staticmethod
    def backward(ctx,dy):
        return torch.bmm(ctx.saved_tensors[0],dy.unsqueeze(2)).squeeze(2),None

def physics(s,u,lib):
    return Transition.apply(cat(s,u.clamp(-1,1)),lib)
def observe_world(world,state,x):
    obs=x[:,17:].reshape(-1,8,6)
    ego=cat(x[:,7:10],x[:,4:6])
    measurements=cat(obs[:,:,:3]+x[:,None,:3],obs[:,:,3:],obs[:,:,:3],ego[:,None,:].expand(-1,8,-1))
    return world.step(state,measurements)
def pair(state,passed):
    zero=state.new_zeros((len(state),2,W))
    allg=torch.cat([state,zero],1)
    return torch.stack([allg[torch.arange(len(state)),passed+i] for i in range(2)],1)
lead=.62
# Fixed on the original validation split before training the final comparison.
INTERCEPT=.70
def feature(g,s,u):
    seen=g[:,:,-2:-1]
    # Inertial state is shared with the simulator. Reproject into the moving frame.
    p=(g[:,:,:3]-s[:,None,:3])*seen
    dx=p[:,:,0]*.25+(1-seen[:,:,0])*s.new_tensor([.6,1.35])
    # At high frequencies the instantaneous velocity can point away from
    # the crossing. Feed the base controller a secant over the approach.
    w=g[:,:,7].clamp_min(.1)
    horizon=(p[:,:,0]/s[:,7:8].clamp_min(3.3)).clamp(.15,1.2)
    z=w*horizon
    vel=g[:,:,3:5]
    meanvel=vel*torch.sinc(z/torch.pi)[:,:,None]+g[:,:,5:7]*((z.cos()-1)/horizon)[:,:,None]
    blend=((w-1.8)/1.5).clamp(0,1)*lead
    v=vel+(meanvel-vel)*blend[:,:,None]
    # Shift both openings toward their predicted center at the time of arrival.
    eta=(p[:,:,0]/s[:,7:8].clamp_min(3.35)).clamp(.02,1.9)
    angle=eta*w
    shift=g[:,:,5:7]*(angle.cos()-1)[:,:,None]+vel*(angle.sin()/w)[:,:,None]
    target=p[:,:,1:]+INTERCEPT*shift*seen
    scaled=(1-INTERCEPT)*v
    enc=torch.stack([dx.clamp(-.4,2.7),target[:,:,0]*.5,target[:,:,1],scaled[:,:,0],scaled[:,:,1],dx*0+.75],2)
    motion=cat(s[:,7:8]*.25,s[:,8:10]/3,s[:,4:6]*3,s[:,10:12]/6,u)
    # Keep only the forecast features; never pass the absolute ring coordinates.
    latent=cat(g[:,:,5:8],F.pad(g[:,:,8:8+H],(0,320-H))*.20,g[:,:,-2:])
    off=p[:,0,1:].norm(dim=1,keepdim=True)
    bend=(p[:,1,1:]-p[:,0,1:]).norm(dim=1,keepdim=True)*seen[:,1]
    return cat(enc.flatten(1),motion,latent.flatten(1),s[:,6:7],s[:,12:13]/6,s[:,13:17]-.25,off-.8,bend-1.3)
D=22+2*(320+5)+8
class actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=bootstrap().requires_grad_(False)
        self.adjust=nn.Sequential(nn.Linear(D,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,3))
        self.skip=nn.Linear(2,3)
        with torch.no_grad():
            self.adjust[-1].weight.zero_(); self.adjust[-1].bias.zero_()
            self.skip.weight.zero_();self.skip.bias.zero_()
    def forward(self,x):
        return self.base(x[:,:22])+self.adjust(x)+self.skip(x[:,-2:])
def load_actor(file='actor.pt'):
    net=actor();net.load_state_dict(torch.load(file,weights_only=True));return net.eval()
def reset(sim,base,loss,first,span):
    sim.sensor(1,loss);sim.window(first,span);sim.reset(base,1.)
    return torch.zeros(N,8,W),torch.zeros(N,dtype=torch.long),torch.zeros(N,3)
@torch.no_grad()
def fly(sim,world,net,base,loss,first,span,noise=0.,record=False,callback=None):
    h,k,u=reset(sim,base,loss,first,span)
    live=torch.ones(N,dtype=torch.bool);history=[]
    for t in range(201):
        x=sim.dump()
        h=observe_world(world,h,x)
        s=x[:,:17].contiguous();g=pair(h,k)
        if callback:callback(t,s,g,u,k,live)
        if not live.any() or t==200:break
        a=net(feature(g,s,u))
        if noise:a+=noise*torch.randn_like(a)
        a=a.clamp(-1,1)
        sim.advance(a,False)
        nk=torch.tensor(sim.meta[:,2]).long()
        alive=torch.tensor(sim.meta[:,1]==0)
        if record:history.append((s,g,u,live,(nk-k).float(),alive))
        k=nk;u=a;live=alive
    return sim.meta.copy(),history
if __name__=='__main__':
    sim=Fleet();w=load_world();a=actor()
    torch.manual_seed(0)
    sim.reset(8765432,1.)
    x=sim.dump()[:,:17].contiguous()
    u=torch.rand(128,3)*1.4-.7
    y=physics(x,u,sim.lib);sim.advance(u,False)
    true=sim.dump()[:,:17]
    print('one step mean translation error (m)',(y[:,:3]-true[:,:3]).norm(dim=1).mean().item())
    u.requires_grad_();b=torch.randn(128,3)
    grad=torch.autograd.grad((physics(x,u,sim.lib)[:,:3]*b).sum(),u)[0]
    d=torch.randn_like(u);step=.001
    diff=((physics(x,u.detach()+d*step,sim.lib)-physics(x,u.detach()-d*step,sim.lib))[:,:3]*b).sum(1)/(2*step)
    print('directional derivative cosine',F.cosine_similarity((grad*d).sum(1),diff,dim=0).item())
    for gap in [0,8]:
        m,_=fly(sim,w,a,416000000,.12,np.full(N,32),np.full(N,gap))
        print('validation',gap,(m[:,1]==1).sum(),m[:,2].mean(),m[m[:,1]==1,3].mean())
