"""Paired forecasts from one shared prefix. Separate from controller returns."""
import importlib.util
from pilot import *
from harmonic import predict as harmonic
import world as wm

def prior_model(path):
    spec=importlib.util.spec_from_file_location('previous',path/'world.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    net=old.GateModel()
    net.load_state_dict(torch.load(path/'gate.pt',weights_only=True))
    return old,net.eval()

def fetch(width,seed):
    prev=wm.H,wm.W
    wm.H=width;wm.W=width+13
    try:model=wm.load_world(f'gate-{width}-{seed+100}.pt')
    finally:wm.H,wm.W=prev
    return model

@torch.no_grad()
def run(dev):
    sim=Fleet()
    old,initial=prior_model(Path('previous') if Path('previous').exists() else Path('../coupled'))
    labels=['reference','width','scaled','cv','harmonic']
    if dev:labels.remove('width')
    # Two tests on development data and an independent frozen-diagnostics set.
    bases=(1063000000,1065000000) if dev else (1322000000,1326000000,1330000000,1334000000)
    with open('horizon-dev.csv' if dev else 'horizon.csv','w',newline='') as f:
        log=csv.writer(f);log.writerow(['seed','course','speed','gate','horizon',*labels,*['depth_'+k for k in labels]])
        for speed in ([2.,0.] if dev else [0.,1.,1.5,2.]):
            sim.lib.set_gate_speed(C.c_double(speed))
            for base in bases:
                policy=bootstrap()
                sim.sensor(1,.12);sim.window(np.zeros(N),np.zeros(N))
                obs=sim.reset(base,1.)
                prefix=[]
                for t in range(21):
                    prefix.append(sim.dump())
                    if t<20:obs=sim.advance(policy(obs).clamp(-1,1),False)
                x=prefix[-1]
                ids=torch.tensor(sim.meta[:,2]).long()[:,None]+torch.arange(2)
                valid=(torch.tensor(sim.meta[:,1])==0)[:,None]&(ids<8)
                i,j=torch.where(valid)
                k=ids[i,j]
                detected=torch.stack([u[:,22::6] for u in prefix]).bool().any(0)
                keep=detected[i,k]
                i=i[keep];k=k[keep]
                def forecast(model,width):
                    prev=wm.H,wm.W
                    if width:
                        wm.H=width;wm.W=width+13
                        s=torch.zeros(N,8,wm.W)
                    else:s=torch.zeros(N,8,old.W)
                    try:
                        for x0 in prefix:
                            if width:s=observe_world(model,s,x0)
                            else:
                                o=x0[:,17:].reshape(-1,8,6)
                                m=cat(o[:,:,:3]+x0[:,None,:3],o[:,:,3:])
                                s=model.step(s,m)
                        g=s[i,k]
                        assert g[:,-2].bool().all()
                        out=[]
                        for _ in range(21):
                            out.append(g[:,:3]);g=model.step(g)
                        return torch.stack(out).numpy()
                    finally:wm.H,wm.W=prev
                tracker=x[:,17:].reshape(N,8,6)[i,k]
                p=tracker[:,:3]+x[i,:3]
                v=cat(tracker[:,:1]*0,tracker[:,3:5])
                cv=torch.stack([p+.1*j*v for j in range(21)]).numpy()
                bank=harmonic([v.numpy() for v in prefix],i.tolist(),k.tolist())
                previous=forecast(initial,0)
                paths={}
                for seed in ([62] if dev else range(62,67)):
                    choices=[previous]
                    if not dev:choices.append(forecast(fetch(96,seed),96))
                    paths[seed]=np.stack([*choices,forecast(fetch(320,seed),320),cv,bank],1)
                # Pull target positions only after saving every predicted path.
                for t in range(21):
                    truth=torch.empty(N,8,3)
                    sim.lib.future_labels(C.c_double(t*.1),C.c_void_p(truth.data_ptr()))
                    for seed,forecasts in paths.items():
                        delta=forecasts[t]-truth[i,k].numpy()
                        errors=np.linalg.norm(delta,axis=2)
                        for n,(lane,gate) in enumerate(zip(i.tolist(),k.tolist())):
                            log.writerow([seed,base+lane*7211,speed,gate+1,t/10,
                                 *np.round(errors[:,n],7),*np.round(abs(delta[:,n,0]),7)])
                f.flush()
            print(speed,flush=True)
    rows=list(csv.DictReader(open('horizon-dev.csv' if dev else 'horizon.csv')))
    for speed in ('2.0','0.0'):
        for t in ('0.0','1.6','2.0'):
            ds=[r for r in rows if r['horizon']==t and r['speed']==speed]
            print(speed,t,len(ds),{q:round(np.mean([float(r[q]) for r in ds]),4) for q in labels})
if __name__=='__main__':run('--dev' in sys.argv)
