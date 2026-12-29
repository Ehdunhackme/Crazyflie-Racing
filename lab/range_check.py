"""Independent forecast-only evaluation after the range ablation is frozen."""
import argparse
from pilot import *
import world as wm
import ablate_range as ablation
from collections import defaultdict

@torch.no_grad()
def collect():
    policy=bootstrap();sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    pairs=[(load_world(weights(seed)),load_world('without-range/'+weights(seed))) for seed in range(62,67)]
    with open('range-test.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['seed','course','gate','full','without','full_depth','without_depth'])
        for base in (1340000000,1343000000,1346000000,1349000000):
            sim.sensor(1,.12);sim.window(np.zeros(N),np.zeros(N))
            obs=sim.reset(base,1.)
            prefix=[sim.dump()]
            for t in range(20):
                obs=sim.advance(policy(obs).clamp(-1,1),False);prefix.append(sim.dump())
            ids=torch.tensor(sim.meta[:,2]).long()[:,None]+torch.arange(2)
            i,j=torch.where((torch.tensor(sim.meta[:,1])==0)[:,None]&(ids<8))
            k=ids[i,j]
            detected=torch.stack([u[:,22::6] for u in prefix]).bool().any(0)
            keep=detected[i,k]
            i=i[keep];k=k[keep]
            predictions=[]
            for seed,(full,without) in enumerate(pairs,62):
                paths=[]
                try:
                    for net,build in [(full,ablation.original),(without,ablation.mask)]:
                        wm.inputs=build
                        h=torch.zeros(N,8,W)
                        for x in prefix:h=observe_world(net,h,x)
                        h=h[i,k]
                        for _ in range(20):h=net.step(h)
                        paths.append(h[:,:3].clone())
                finally:wm.inputs=ablation.original
                predictions.append(torch.stack(paths))
            truth=torch.empty(N,8,3)
            sim.lib.future_labels(C.c_double(2.),C.c_void_p(truth.data_ptr()))
            for seed,paths in enumerate(predictions,62):
                residual=paths-truth[i,k]
                for lane,gate,z in zip(i.tolist(),k.tolist(),residual.transpose(0,1)):
                    wr.writerow([seed,base+lane*7211,gate+1,*z.norm(dim=1).tolist(),*z[:,0].abs().tolist()])
            f.flush()

def report():
    rows=list(csv.DictReader(open('range-test.csv')))
    rows.sort(key=lambda r:(int(r['seed']),int(r['course']),int(r['gate'])))
    a=np.array([[float(r[k]) for k in ['full','without','full_depth','without_depth']] for r in rows]).reshape(5,-1,4)
    keys=[(int(r['course']),int(r['gate'])) for r in rows]
    n=a.shape[1]
    assert keys==keys[:n]*5 and len(set(keys))==n
    group=np.unique([r[0] for r in keys[:n]],return_inverse=True)[1]
    counts=np.bincount(group)
    rng=np.random.default_rng(9741)
    wc=rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),5000)
    ws=rng.multinomial(5,[.2]*5,5000)/5
    def interval(x):
        course=np.stack([np.bincount(group,weights=p) for p in x])
        dist=np.einsum('rs,si,ri->r',ws,course,wc,optimize=False)/(wc@counts)
        return np.percentile(dist,[2.5,97.5]).tolist()
    d=dict(n=n,courses=len(counts),means=a.mean((0,1)).tolist(),
        delta=interval(a[:,:,0]-a[:,:,1]),depthDelta=interval(a[:,:,2]-a[:,:,3]))
    Path('range.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
if __name__=='__main__':
    if '--report' not in sys.argv:collect()
    report()
