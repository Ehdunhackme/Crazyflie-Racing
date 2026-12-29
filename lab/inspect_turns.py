"""Explain failure modes on development panels. Cannot load test scores."""
from trial import *
import sys

def inspect(candidate,stage,mode):
    cfg=CANDIDATES[candidate]
    assert cfg is not None
    sim=Fleet()
    out=Path('turns')
    out.mkdir(exist_ok=True)
    with open(out/f'{stage}-{mode}-{candidate}.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('seed,base,lane,speed,span,gate,time,missing,margin,time_left,order,count,age,vx,dist,dx,fy,fz,cy,cz,ty,tz,ey,ez,aim_error,raw_error,q90,command_x,command_y,command_z'.split(','))
        for p in sorted(Path('sensitivity').glob(f'{stage}-{mode}-{candidate}*.csv')):
            for r in csv.DictReader(p.open()):
                if int(r['finish'])==128:continue
                seed,b,gap=map(int,[r['seed'],r['base'],r['gap']])
                speed=float(r['speed'])
                assert (seed,b,speed,gap) in suites(stage) and b<1400000000
                sim.lib.set_gate_speed(C.c_double(speed))
                first=starts(b)
                w,net,a=components(mode,seed)
                gov=Arrival(seed,cfg)
                raw=torch.zeros(N,8,W)
                count=torch.zeros(N,10,dtype=torch.long)
                snapshots=[]
                def log(t,s,g,u,k,live,cmd):
                    nonlocal raw
                    x=sim.dump()
                    count[:,:8]+=x[:,22::6].long()
                    raw=observe_world(w,raw,x)
                    n,age,eta,risk=gov.forecast(s,g,k,count)
                    snapshots.append((t,s.clone(),k.clone(),g[:,:,:8].clone(),pair(raw,k)[:,:,:8].clone(),n,age,risk,cmd))
                m,_=race(sim,w,net,b,.12,first,np.full(N,gap),a,
                    guard=partial(reserve,threshold=.395),uncertainty=gov,
                    geometry=partial(gov.aim,base=partial(geometry,blend=1.)),reserve_turn=gov.limit_turn,
                    pace=gov.pace,objective=gov.preferred,callback=log)
                assert int(m[:,2].sum())==int(r['gates'])
                crossings=hits(sim)
                for i in np.where(m[:,1]==3)[0].tolist():
                    j=int(m[i,2])
                    end,dy,dz,_,clearance=crossings[i,j]
                    label=torch.empty(N,8,3)
                    sim.lib.future_labels(C.c_double(end-sim.record(i)[0]),C.c_void_p(label.data_ptr()))
                    truth=label[i,j].numpy()
                    print(candidate,seed,b,i,round(clearance,3),round(end-first[i]/10-gap/10,3),flush=True)
                    for t,s,k,g,z,n,age,risk,cmd in snapshots:
                        o=j-int(k[i])
                        if o not in [0,1] or end<t*.1 or end>t*.1+2.5:continue
                        def future(state):
                            p=state[i,o].numpy()
                            w=max(float(p[7]),.01)
                            phase=w*(end-.1*t)
                            return p[1:3]+(np.cos(phase)-1)*p[5:7]+np.sin(phase)*p[3:5]/w
                        rawerr=future(z)-truth[1:]
                        planerr=future(g)-truth[1:]
                        baseerr=(z[i,o,1:3]-z[i,o,5:7]).numpy()-truth[1:]
                        wr.writerow([seed,b,i,speed,gap,j+1,round(end,4),round(end-(first[i]+gap)/10,4),round(clearance,5),
                            round(end-.1*t,4),o,int(n[i,o]),round(float(age[i,o]),2),float(s[i,7]),truth[0]-float(s[i,0]),
                            float(g[i,o,0])-truth[0],*rawerr,*baseerr,*planerr,dy,dz,
                            np.linalg.norm(planerr),np.linalg.norm(rawerr),float(risk[i,o]),*cmd[i].tolist()])
                f.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('setting',choices=CANDIDATES,nargs='+')
    p.add_argument('--stage',choices=['select','expand','gap'],default='select')
    p.add_argument('--mode',default='refined')
    a=p.parse_args()
    for name in a.setting:inspect(name,a.stage,a.mode)
