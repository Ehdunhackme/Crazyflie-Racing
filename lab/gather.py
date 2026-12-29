"""Collect training-only sighting sequences. Ground truth is stored separately.
Run from the experiment directory. Point --source at the earlier 320-unit actor.
"""
import argparse,importlib.util,sys
from pathlib import Path
def source(path):
    # Load the historical policy with its original feature construction.
    pr=Path(path).resolve()
    sys.path.insert(0,str(pr))
    from pilot import Fleet,torch,np,C,bootstrap,actor,observe_world,reset,W,feature,pair,GateModel
    w=GateModel()
    w.load_state_dict(torch.load(pr/'gate.pt',weights_only=True))
    a=actor()
    a.load_state_dict(torch.load(pr/'flight-51/actor.pt',weights_only=True))
    return w.eval(),a.eval()

def run(legacy,count):
    old,policy=source(legacy)
    from pilot import Fleet,torch,np,C,bootstrap,observe_world,reset,W,feature,pair
    import time
    torch.set_grad_enabled(False)
    torch.manual_seed(413)
    sim=Fleet();initial=bootstrap()
    n=128
    def label(t):
        out=torch.empty(n,8,3)
        sim.lib.future_labels(C.c_double(t),C.c_void_p(out.data_ptr()))
        return out.double()
    def trajectory():
        # Fit simulator targets for supervision. Never sent to the learner as inputs.
        origin=sim.dump(True)[1].double()
        p=torch.stack([label(.3*j)[:,:,1:] for j in range(4)],0)
        d=p.diff(dim=0)
        omega=torch.acos(((d[0]+d[2])*d[1]).sum(2,keepdim=True)/d[1].square().sum(2,keepdim=True)*.5)/.3
        assert omega.isfinite().all() and omega.min()>.8 and omega.max()<6.7
        v=origin[:,:,3:5]
        c=(p[0]+v*(.3*omega).sin()/omega-p[1])/(1-(.3*omega).cos())
        y=torch.cat([origin[:,:,:3],c,v,omega],2)
        for t in (1.1,4.,9.):
            ideal=p[0]+c*((t*omega).cos()-1)+v*(t*omega).sin()/omega
            assert (ideal-label(t)[:,:,1:]).norm(dim=-1).max()<.002
        return y.float()
    pieces=[];idx=[];clock=time.time()
    for k in range(count):
        # Train on both the original spectrum and faster gates, holding out whole courses.
        base=212000000+k*1600000
        rng=np.random.default_rng(71139+k)
        speed=0. if k%4<2 else float(rng.uniform(1.,2.12))
        if k%8==7:speed=2.
        legacy_driver=k%2==1
        sim.lib.set_gate_speed(C.c_double(speed))
        h,passed,u=reset(sim,base,float(rng.uniform(.03,.24)),
                   rng.integers(16,51,n),rng.integers(0,16,n))
        obs=torch.from_numpy(sim.obs)
        y=trajectory()
        alive=torch.ones(n,dtype=torch.bool)
        # Pad sequences of detections with zeros, preserving elapsed times.
        events=torch.zeros(n*8,28,14)
        length=torch.zeros(n*8,dtype=torch.long)
        for j in range(124):
            x=sim.dump()
            det=x[:,17:].reshape(n,8,6)
            rows,gate=torch.where((det[:,:,5]>0)&alive[:,None])
            index=8*rows+gate
            ok=length[index]<28
            index,rows,gate=index[ok],rows[ok],gate[ok]
            events[index,length[index]]=torch.cat([torch.full((len(rows),1),.1*j),
              det[rows,gate,:5],x[rows,:3],x[rows,7:10],x[rows,4:6]],1)
            length[index]+=1
            if legacy_driver:
                h=observe_world(old,h,x)
                a=policy(feature(pair(h,passed),x[:,:17],u))
            else:a=initial(obs)
            u=(a+.06*torch.randn_like(a)).clamp(-1,1)
            obs=sim.advance(u,False)
            passed=torch.tensor(sim.meta[:,2],dtype=torch.int64)
            alive=torch.tensor(sim.meta[:,1]==0)
            if not alive.any():break
        valid=length>1
        pieces.append((events[valid],y.reshape(-1,8)[valid],length[valid],
                     (base+7211*torch.arange(n).repeat_interleave(8))[valid]))
        idx.append([base,int((valid.view(n,8)[112:]).sum()),int(legacy_driver),speed,int(valid.sum()),round(time.time()-clock,3)])
        if k%8==7 or k==count-1:print(k+1,sum(r[-2] for r in idx),idx[-1][-1],flush=True)
    import csv
    tag='observations' if count==64 else 'gather-pilot'
    with open(tag+'.csv','w',newline='') as f:
        log=csv.writer(f);log.writerow(['base','validation','closed_loop','speed','tracks','wall']);log.writerows(idx)
    packed=tuple(torch.cat(p,0) for p in zip(*pieces))
    lane=(packed[-1]-212000000)%1600000//7211
    mask=lane>=112
    assert not set(packed[-1][mask].tolist()) & set(packed[-1][~mask].tolist())
    torch.save((*packed,mask),tag+'.pt')
    print('tracks train/validation',int((~mask).sum()),int(mask.sum()))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default='../coupled')
    parser.add_argument('--count',type=int,default=64)
    args=parser.parse_args()
    run(args.source,args.count)
