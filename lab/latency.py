"""Single stream control timing on recorded development inputs.

Includes the observer and planner given the fit and state. Excludes rasterizing
the masks, the circle fits themselves, simulator steps and any device I/O.
"""
from racer import *

@torch.no_grad()
def timing(output='latency.csv'):
    sim=Fleet()
    seed=62
    w,a,p=components('refined',seed)
    base=1140000000
    sim.lib.set_gate_speed(C.c_double(2.))
    from apprentice import folder
    student=load_actor(folder('imitate',seed)/'actor.pt')
    check=torch.zeros(N,8,W)
    tape=[]
    def capture(t,s,g,u,k,live,cmd):
        nonlocal check
        batch=sim.dump()
        check=observe_world(w,check,batch)
        if not live[0]:return
        if t<78:
            short=student(feature(pair(check,k),s,u)).clamp(-1,1)
            tape.append((batch[0:1].clone(),u[0:1].clone(),k[0:1].clone(),
                         cmd[0:1].clone(),short[0:1].clone()))
    # Select lane zero before looking at the race. Keep the actual state and
    # command at each step. Reset the observer on each timing repeat.
    deploy(sim,w,a,base,.12,starts(base),np.full(N,16),p,mode='refined',callback=capture)
    assert len(tape)>20
    governor=Arrival(seed)
    settings=p[0:1].clone()
    def trial(fast=False):
        counts=torch.zeros(1,10,dtype=torch.long)
        raw=torch.zeros(1,8,W)
        bias=torch.zeros(1,3)
        last=None
        trace=[]
        for index,(x,u,k,ref,student_ref) in enumerate(tape):
            start=time.perf_counter_ns()
            s=x[:,:17]
            raw=observe_world(w,raw,x)
            if fast:
                g=pair(raw,k)
                mid=time.perf_counter_ns()
                act=student(feature(g,s,u)).clamp(-1.,1.)
                end=time.perf_counter_ns()
                gap=float((student_ref-act).abs().max())
                trace.append([index,(mid-start)*1e-6,(end-start)*1e-6,gap])
                continue
            counts[:,:8]+=x[:,22::6].long()
            if last is not None:
                bias=.35*bias+.65*(s[:,7:10]-last[:,7:10]).clamp(-.18,.18)
            g=governor.aim(pair(raw,k),raw,k,s,counts,base=partial(geometry,blend=1.))
            mid=time.perf_counter_ns()
            gains=governor.pace(s,g,k,settings)
            forecast=predict(w,a,sim.lib,s,g,u,gains,bias)
            act=correct(*forecast,gains,prefer=governor.preferred(s,k,forecast[1],forecast[2]))
            act=governor.limit_turn(s,act,forecast[1],forecast[2],g)
            act=governor(s,g,act,k,counts)
            act=reserve(s,act,sim.lib,threshold=.395)
            last=physics(s,act,sim.lib)
            end=time.perf_counter_ns()
            trace.append([index,(mid-start)*1e-6,(end-start)*1e-6,float((ref-act).abs().max())])
        return trace
    # Alternate which policy runs first. Both see lane zero of the
    # *same* flight. This measures inference, not comparative flight time.
    trial();trial(True)
    rows={True:[],False:[]}
    for j in range(5):
        for fast in ((False,True) if j%2==0 else (True,False)):
            rows[fast].extend([[j,*r] for r in trial(fast)])
    for fast,file in ((False,output),(True,output.replace('latency','latency-student'))):
        with open(file,'w',newline='') as f:
            out=csv.writer(f)
            out.writerow(['repeat','tick','observer_ms','total_ms','command_gap'])
            out.writerows(rows[fast])
        vals=np.loadtxt(file,delimiter=',',skiprows=1)
        print(file,len(vals),'ticks, observer and total ms, p50, p95, p99',np.percentile(vals[:,2:4],[50,95,99],0),flush=True)
        print('max command discrepancy from 128-lane calculation',vals[:,4].max(),flush=True)
        assert vals[:,4].max()<1.e-3
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--local',action='store_true')
    timing('latency-local.csv' if cli.parse_args().local else 'latency.csv')
