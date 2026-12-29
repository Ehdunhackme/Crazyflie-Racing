"""Compare all state groups to MuJoCo with domain randomization turned off.
Checks exercise both roll directions, longer action sequences and gradients.
"""
from pilot import *

def nominal():
    sim=Fleet()
    for sign in (-1.,1.):
        sim.reset(386000000,1.)
        assert hasattr(sim.lib,'nominal_test')
        sim.lib.nominal_test()
        initial=sim.dump()[:,:17]
        a=torch.tensor([[.3,sign*.35,.08]]*N)
        expected=physics(initial,a,sim.lib)
        sim.advance(a,False)
        truth=sim.dump()[:,:17]
        assert (expected[:,10]*sign<0).all() and (truth[:,10]*sign<0).all()
        print('roll check',sign,(truth-expected).abs().max().item())
        assert (truth-expected).abs().max()<.0002
    torch.manual_seed(14)
    sim.reset(383000000,1.)
    sim.lib.nominal_test()
    init=sim.dump()[:,:17]
    s=init
    log=[]
    for tick in range(14):
        cmd=.75*torch.rand(N,3)-.375
        cmd[:,0]=.18*cmd[:,0]+.075
        cmd[:,2]*=.30
        s=physics(s,cmd,sim.lib)
        sim.advance(cmd,False)
        real=sim.dump()[:,:17]
        assert (sim.meta[:,1]==0).all()
        err=real-s
        row=[tick+1,*[float(err[:,i:j].norm(dim=1).max()) for i,j in [(0,3),(3,7),(7,10),(10,13),(13,17)]]]
        log.append(row)
    print('max error at 1.4s (p,q,v,w,m)',log[-1])
    assert np.max(np.array(log)[:,1:])<.0002
    with open('physics-nominal.csv','w',newline='') as stream:
        wr=csv.writer(stream);wr.writerow(['tick','position','attitude','velocity','rates','motor']);wr.writerows(log)
    b=torch.randn_like(init[:,:3])
    u=(torch.rand(N,3)*.8-.4).requires_grad_(True)
    directions=torch.randn_like(u)
    def endpoint(u):
        p=init
        for k in range(8):p=physics(p,u if k==0 else .4*u,sim.lib)
        return (p[:,:3]*b).sum(1)
    grad=torch.autograd.grad(endpoint(u).sum(),u)[0]
    along=(grad*directions).sum(1)
    eps=.001
    brute=(endpoint(u.detach()+eps*directions)-endpoint(u.detach()-eps*directions))/(2*eps)
    cosine=float(F.cosine_similarity(along,brute,dim=0))
    print('0.8s gradient cosine',cosine)
    assert cosine>.999
if __name__=='__main__':nominal()
