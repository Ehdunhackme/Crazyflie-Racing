import numpy as np,torch,time
from feedback import hits
from pilot import load_world,weights
from .courses import PILOT
from .sim import Branch
from .student import Student
from .paired import collect,PULSE

def test():
    torch.set_num_threads(1)
    seed=62
    t0=time.perf_counter()
    w=load_world(weights(seed))
    u=Student(seed)
    sim=Branch()
    b=PILOT[2]
    ref=u.race(sim,w,b,2.,20)
    truth=hits(sim)
    for pulse,progress in ((0.,False),(PULSE,False),(0.,True),(.5,True)):
        data,m,sums=collect(sim,w,u,b,2.,20,np.random.default_rng(71),offset=2,pulse=pulse,check=True,progress=progress)
        assert np.array_equal(ref,m) and np.array_equal(truth,hits(sim))
        if not pulse:
            assert not sums['signal'] and not (data.delta!=0).any()
        else:
            assert sums['signal']>0
        print('probe',pulse,progress,sums,round(time.perf_counter()-t0,2),flush=True)
    sim.close()
if __name__=='__main__':test()
