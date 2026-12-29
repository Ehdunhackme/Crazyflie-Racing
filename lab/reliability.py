"""Independent calibration from matched sighting histories, after freezing all predictions."""
from pilot import *
from course import SEEDS,CALIBRATION_BASES
from confidence_model import features,REFERENCE_V
import confidence_model as cm
import json,hashlib,math

TEST=CALIBRATION_BASES
CHECK=(16,20)
@torch.no_grad()
def accumulate(sim,base,camera,models):
    sim.lib.set_gate_speed(C.c_double(2.))
    sim.sensor(1,.12);sim.window(np.zeros(N),np.zeros(N))
    obs=sim.reset(base,1.)
    prefix=[sim.dump()]
    for tick in range(20):
        obs=sim.advance(camera(obs).clamp(-1.,1.),False)
        prefix.append(sim.dump())
    gates=torch.tensor(sim.meta[:,2]).long()[:,None]+torch.arange(2)
    lane,slot=torch.where((torch.tensor(sim.meta[:,1])==0)[:,None]&(gates<8))
    idx=gates[lane,slot]
    # Labels describe motion at the end of the recorded prefix, t=2 s.
    # Reconstruct other instants from the oscillator. Never feed these labels
    # into the policy, the point forecast or the confidence head.
    def labels(dt):
        p=torch.empty(N,8,3)
        sim.lib.future_labels(C.c_double(dt),C.c_void_p(p.data_ptr()))
        return p[lane,idx].double()
    targets=sim.dump(True)[1][lane,idx].double()
    centers=torch.stack([labels(.3*i)[:,1:] for i in range(4)])
    delta=centers.diff(dim=0)
    w=torch.acos(((delta[0]+delta[2])*delta[1]).sum(1,keepdim=True)/delta[1].square().sum(1,keepdim=True)*.5)/.3
    assert (w>3.6).all() and (w<6.35).all()
    velocity=targets[:,3:5]
    c=(centers[0]+velocity*(.3*w).sin()/w-centers[1])/(1-(.3*w).cos())
    def pos(dt):
        return centers[0]+c*((dt*w).cos()-1)+(velocity/w)*(dt*w).sin()
    for dt in (-1.,1.6,2.):assert (pos(dt)-labels(dt)[:,1:]).norm(dim=-1).max()<.002
    table=torch.tensor(np.loadtxt('confidence.csv',delimiter=',',skiprows=1)[:,6].reshape(5,16,31).mean(0))
    for seed,(world,model) in models.items():
        count=torch.zeros(N,8,dtype=torch.long);state=torch.zeros(N,8,W)
        for j,x in enumerate(prefix):
            state=observe_world(world,state,x)
            seen=x[:,22::6].bool()
            count+=seen.long()
            keep=seen[lane,idx]
            if not keep.any():continue
            n=count[lane,idx]
            g=state[lane,idx]
            q=model(features(g[:,8:8+H],n))
            dx=g[:,0:1]-targets[:,0:1]
            for tick in CHECK:
                tau=tick*.1
                a=tau*g[:,7:8]
                pred=g[:,1:3]+g[:,5:7]*(a.cos()-1)+g[:,3:5]*a.sin()/g[:,7:8].clamp_min(.1)
                common=tau+.1*j-2.
                err=(pred-pos(common)).norm(dim=1)
                when=(pred-pos(common-dx/REFERENCE_V)).norm(dim=1)
                base_q=table[(n-1).clamp(0,15),tick]
                values=torch.stack([err,when,base_q,q[:,0,tick,1],q[:,1,tick,1]],1).numpy()
                for i in np.flatnonzero(keep.numpy()):
                    yield [seed,base+7211*int(lane[i]),int(idx[i])+1,int(n[i]),j,tick,*values[i].round(7)]

def make():
    assert Path('frozen.json').is_file(),'Freeze the policy before calibration testing.'
    sim=Fleet()
    agents={seed:(load_world(weights(seed)),cm.load(seed+100)) for seed in SEEDS}
    with open('coverage.tmp','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('seed,course,gate,sightings,last_tick,horizon,transverse,arrival,table,radial90,arrival90'.split(','))
        for base in TEST:
            wr.writerows(accumulate(sim,base,bootstrap(),agents));f.flush()
    Path('coverage.tmp').replace('coverage.csv')

if __name__=='__main__':make()
