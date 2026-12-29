"""Initial replay for learning gate motion. Distinct seeds from evaluation."""
from fleet import *
N=128
def bootstrap():
    pilot=mlp(3,1.)
    pilot.load_state_dict(torch.load('camera-best.pt',weights_only=True,map_location='cpu'))
    return pilot
@torch.no_grad()
def gather():
    torch.manual_seed(129)
    sim=Fleet(N);actor=bootstrap()
    rng=np.random.default_rng(103)
    data=[]
    for k in range(32):
        speed=0. if k%2==0 else .84+1.24*(k//2)/15
        sim.lib.set_gate_speed(C.c_double(speed))
        sim.window(rng.integers(16,49,N),rng.integers(0,12,N))
        sim.sensor(1,.12)
        obs=sim.reset(504000000+k*2000000,1.)
        rows=[]
        valid=torch.ones(N)
        for t in range(106):
            x,y=sim.dump(True)
            sensor=x[:,17:].reshape(N,8,6)
            measured=torch.cat([sensor[:,:,:3]+x[:,None,:3],sensor[:,:,3:]],-1)
            rows.append(torch.cat([measured,y,valid[:,None,None].expand(-1,8,1)],2))
            a=actor(obs)+.05*torch.randn(N,3)
            a[:,0]+=.05
            obs=sim.advance(a,False)
            valid=torch.tensor(sim.meta[:,1]==0).float()
        data.append(torch.stack(rows,2).flatten(0,1))
    d=torch.cat(data)
    first=d[:,:,5].argmax(1)
    d=d[torch.arange(len(d))[:,None],(first[:,None]+torch.arange(36)).clamp(max=105)]
    d=d[(d[:,0,5]>0)&(d[:,6,12]>0)]
    print('observed tracks',d.shape,flush=True)
    torch.save(d,'tracks.pt')
if __name__=='__main__':gather()
