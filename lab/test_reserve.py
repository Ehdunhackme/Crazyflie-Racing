"""Unit checks for unseen-gate fallback and observation-triggered release."""
from reserve import Recovery,Config
from arrival import Settings,Arrival
import torch

def test():
    cfg=Settings(mix=0.,cruise=2.45)
    shared=Arrival(62,cfg)
    q=Recovery(62,cfg,Config(.46,.8,.45,.55,speed=.5,radius=.595))
    m=7
    a=torch.zeros(m,3);a[:,0]=.9
    g=torch.zeros(m,2,333);g[:,:,0]=3.8;g[:,:,2]=2.1;g[:,:,-2]=1.
    s=torch.zeros(m,17);s[:,7]=2.4;s[:,2]=2.1
    counts=torch.ones(m,10,dtype=torch.long)*2
    k=torch.tensor([3,3,3,3,0,8,3])
    # Unseen, fresh, eligible, too little braking room, first, finished, accurate.
    g[3,0,0]=1.4
    n=torch.full((m,2),2)
    n[[0,4,5],0]=0
    age=torch.full((m,2),1.8)
    age[1,0]=0.
    rad=torch.full((m,2),.62)
    rad[6,0]=.3
    def command():
        for policy in [q,shared]:
            policy.transition=n,age,torch.zeros_like(age),rad
        baseline=shared(s,g,a,k,counts)
        actual=q(s,g,a,k,counts)
        assert actual.isfinite().all() and actual.abs().max()<=1
        assert torch.equal(actual[~q.record[-1]],baseline[~q.record[-1]])
        return actual
    command()
    assert q.record[-1].tolist()==[True,False,True,False,False,False,False]
    rad[:]=.1
    command()
    assert q.record[-1][0] and q.record[-1][2]
    n[:]=3;age[:]=0.
    command()
    assert not q.record[-1].any()
    print('Unseen flag, stale trigger, braking room, latch, release and action limits agree.')
if __name__=='__main__':test()
