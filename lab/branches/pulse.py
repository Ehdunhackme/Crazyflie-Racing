"""Check which action perturbations actually identify gate and margin changes."""
from .paired import *
from .sim import Branch
from .courses import PILOT
from .warm import DIR
from pilot import load_world,weights
import csv,time

def pilot():
    start=time.perf_counter()
    torch.set_num_threads(1)
    sim=Branch()
    w=load_world(weights(62))
    net=Student(62)
    net.residual.load_state_dict(torch.load(DIR/'pilot/imitate-62/residual.pt',weights_only=True))
    with (DIR/'pilot'/'pulses.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        for j,sigma in enumerate((.22,.33,.50,.70)):
            x,m,z=collect(sim,w,net,PILOT[3],2.,16,np.random.default_rng(337),offset=0,pulse=sigma,check=True)
            if not j:writer.writerow(['sigma',*z,'target2','median','p90','wall'])
            d=(x.delta.norm(dim=1)/2).numpy()
            writer.writerow([sigma,*z.values(),x.target.square().mean().item(),np.median(d),np.quantile(d,.9),time.perf_counter()-start])
            print(sigma,z,round(np.median(d),3),round(time.perf_counter()-start,2),flush=True)
            f.flush()
    sim.close()

if __name__=='__main__':pilot()
