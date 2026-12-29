"""The zero residual is an exact replay of the old, unassisted student."""
import numpy as np, torch,time
from .courses import PILOT,starts
from .student import Student
from .sim import Branch
from pilot import Fleet,fly,load_world,weights,N,C
from feedback import hits

def test():
    seed=62
    begin=time.perf_counter()
    sim=Fleet()
    w=load_world(weights(seed))
    student=Student(seed)
    sim.lib.set_gate_speed(C.c_double(2.))
    b=PILOT[0]
    target,_=fly(sim,w,student.base,b,.12,starts(b),np.full(N,16))
    h=hits(sim)
    def save(j,x,a,ref,z,bias):
        assert torch.isfinite(z).all() and z.shape==(128,74)
        assert torch.equal(a,ref)
    out=student.race(sim,w,b,2.,16,save)
    assert np.array_equal(out,target) and np.array_equal(h,hits(sim))
    cnt=lambda p:sum(t.numel() for t in p.parameters())
    print('Teacher replay OK. GRU, base, uncertainty, residual',*[cnt(p) for p in [w,student.base,student.uncertainty,student.residual]])
    print('Fitted weights',sum(t.numel() for t in student.parameters() if t.requires_grad))
    train=Branch()
    m=student.race(train,w,b,2.,16,save)
    assert np.array_equal(m,target) and np.array_equal(h,hits(train))
    train.close()
    print('Training binary reproduces zero-residual student, elapsed',time.perf_counter()-begin)
if __name__=='__main__':test()
