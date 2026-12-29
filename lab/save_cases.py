"""Replay final policy in MuJoCo. Save actual masks and open-loop predictions."""
from racer import *
from course import BASES
def rle(im):
    ends=np.flatnonzero(np.diff(im.reshape(-1)))+1
    return (np.diff(np.r_[0,ends,im.size])*10+im.flatten()[np.r_[0,ends]]).tolist()
@torch.no_grad()
def project(world,actor,lib,s,g,u,first_action,p,bias):
    # Imagine one second without receiving any new gate pixels.
    positions=[];rings=[]
    for j in range(10):
        action=first_action if j==0 else request(actor,s,g,u,p.unbind(-1))
        y=physics(s,action,lib)
        dv=bias*p[:,11:12]*np.exp(-.19*j)
        y[:,:3]+=dv*.05
        y[:,7:10]+=dv
        gp=world.step(g)
        positions.append(y[0,:3].tolist())
        rings.append(gp[0,0,:3].tolist() if gp[0,0,-2] else None)
        if gp[0,0,0]<y[0,0]:
            gp=torch.cat([gp[:,1:],gp[:,1:]*0],1)
        s,g,u=y,gp,action
    return positions,rings
@torch.no_grad()
def replay(sim,w,a,p,entry,*,custom=False):
    course,first,span=map(int,[entry['course'],entry['start'],entry['gap']])
    if custom:
        # Scratch layouts for the standalone runner stay outside all test panels.
        assert 1970000000<=course<1971000000
        base=course
    else:base=max(x for x in BASES if x<=course)
    lane=(course-base)//7211
    assert base+lane*7211==course
    starts=np.random.default_rng(base).integers(18,45,N)
    if custom:starts[lane]=first
    assert 0<=lane<N and starts[lane]==first
    sim.lib.trace_lane(lane)
    speed=float(entry['speed'])
    sim.lib.set_gate_speed(C.c_double(speed))
    storage=np.zeros((4000,49),np.float64)
    sim.lib.trace_on(C.c_void_p(storage.ctypes.data))
    clip=dict(controller=entry['mode'],speed=speed,policy=int(entry['seed']),seed=course,start=first,span=span,rows=[],images=[],trail=[],pred=[],est=[],age=[])
    last=None
    raw=torch.zeros(N,8,W)
    decisions=[]
    bias=torch.zeros(1,3)
    def capture(t,s,g,u,k,live,action):
        nonlocal last,bias,raw
        if t>0 and clip['rows'][-1][16]:return
        row=sim.record(lane)
        img,_=sim.photo(lane)
        if first<=t<first+span:assert not img.any()
        # Independently keep the raw forecast for after-the-fact analysis.
        raw=observe_world(w,raw,sim.dump())
        decisions.append((pair(raw,k)[lane,:,:8].numpy().copy(),round(t/10,1), int(k[lane]),g[lane,:,:8].numpy().copy(),g[lane,:,-2:].numpy().copy(),action[lane].tolist()))
        clip['images'].append(rle(img))
        clip['rows'].append(row.round(7).tolist())
        clip['est'].append(g[lane,0,:3].tolist() if g[lane,0,-2] else None)
        clip['age'].append(round(float(g[lane,0,-1]),1))
        # A diagnostic rollout with the actual first action, then nominal requests.
        if last is not None:
            bias=.35*bias+.65*(s[lane:lane+1,7:10]-last[:,7:10]).clamp(-.18,.18)
        last=physics(s[lane:lane+1],action[lane:lane+1],sim.lib)
        trail,rings=project(w,a,sim.lib,s[lane:lane+1],g[lane:lane+1],u[lane:lane+1],action[lane:lane+1],p[lane:lane+1],bias)
        # Ghost ring belongs to the current gate, never substitute the next gate.
        i=0
        while i<9 and rings[i] and trail[i][0]<rings[i][0]:i+=1
        clip['pred'].append(rings[i] if rings[i] and g[lane,0,-2] else None)
        clip['trail'].append(np.array(trail).round(4).tolist())
    assert entry['mode'] in ('refined','staticpos','firstplan','recover')
    if entry['mode']=='recover':
        from reserve import flight
        from dev_reserve import METHODS
        cfg=METHODS[json.loads(Path('backup.json').read_text())['name']]
        decisions_waiting=[]
        flight(sim,w,a,base,starts,np.full(N,span),p,choice(),cfg,callback=capture,trace=decisions_waiting)
        clip['waiting']=[int(row[lane]) for row in decisions_waiting[:len(clip['rows'])]]
        if not custom:assert sum(clip['waiting'])>0
        m=sim.meta.copy()
    else:m,_=deploy(sim,w,a,base,.12,starts,np.full(N,span),p,mode=entry['mode'],callback=capture)
    if custom:
        entry=dict(entry,time=round(float(m[lane,3]),4),result=int(m[lane,1]),gates=int(m[lane,2]))
    assert abs(m[lane,3]-float(entry['time']))<.001 and m[lane,1]==int(entry['result']), (m[lane],entry)
    if not custom:print(course,first,span,entry['gates'],entry['time'],flush=True)
    crossings=np.zeros((8,5),np.float64)
    sim.lib.crossings(lane,C.c_void_p(crossings.ctypes.data))
    clip['crossings']=crossings.round(6).tolist()
    n=sim.lib.trace_count()
    sim.lib.trace_on(None)
    trace=np.vstack([clip['rows'][0],storage[:n]])
    assert abs(n*.005-float(entry['time']))<1e-5
    passed=crossings[(crossings[:,0]>0)&(crossings[:,4]>=0),0]
    trace[:,15]=(trace[:,0,None]>=passed).sum(1)
    trace[-1,16]=m[lane,1]
    assert int(trace[-1,15])==int(m[lane,2])
    # Keep the dynamics at 200 Hz. Status and sensor observations remain at 10 Hz.
    clip['motion']=trace.round(7).tolist()
    # Diagnostic only. Evaluate the saved phase at the actual crossing, which
    # is unknown at decision time. Ground truth is read after this flight ends.
    clip['attempts']=[]
    for j,(end,dy,dz,radius,clearance) in enumerate(crossings):
        if end<=0:continue
        target=torch.empty(N,8,3)
        sim.lib.future_labels(C.c_double(end-sim.record(lane)[0]),C.c_void_p(target.data_ptr()))
        point=target[lane,j].numpy()
        record={'gate':j+1,'time':float(end),'center':point.tolist(),'error':[float(dy),float(dz)],
                'radius':float(radius-.1),'margin':float(clearance),'predictions':[]}
        for belief,t,passed,state,metadata,cmd in decisions:
            order=j-passed
            if t>=end or t<end-2.5 or order not in (0,1):continue
            item=dict(t=t,order=order,command=cmd)
            seen,age=metadata[order]
            if seen:
                z=state[order]
                w=max(float(z[7]),.01)
                angle=(end-t)*w
                y=z[:3].astype(float)
                y[1:]+=z[5:7]*(np.cos(angle)-1)+z[3:5]*np.sin(angle)/w
                e=belief[order]
                omega=max(float(e[7]),.01)
                phi=(end-t)*omega
                original=e[:3].astype(float)
                original[1:]+=e[5:7]*(np.cos(phi)-1)+e[3:5]*np.sin(phi)/omega
                item.update(age=round(float(age),2),target=y.tolist(),targetError=(y-point).tolist(),
                            forecast=original.tolist(),error=(original-point).tolist())
            record['predictions'].append(item)
        clip['attempts'].append(record)
    return clip
def clips():
    sim=Fleet()
    data=[r for file in sorted(Path('scores').glob('refined-*.csv')) for r in csv.DictReader(file.open())]
    assert len(data)==len(SEEDS)*len(BASES)*128*len(CONDITIONS)
    hard=[r for r in data if float(r['speed'])==2 and int(r['gap'])==16]
    wins=sorted([r for r in hard if r['result']=='1'],key=lambda z:(float(z['time']),z['course'],z['seed']))
    median=wins[len(wins)//2]
    same=[r for r in data if r['course']==median['course'] and r['seed']==median['seed'] and int(r['gap'])==16]
    cases=sorted(same,key=lambda z:-float(z['speed']))
    assert len(cases)==4 and median==cases[0]
    misses=sorted([r for r in hard if r['result']=='3'], key=lambda r:(-float(r['miss_margin']),r['course'],r['seed']))
    if not misses:
        misses=sorted([r for r in data if float(r['speed'])==2 and int(r['gap'])==20 and r['result']=='3'],
                      key=lambda r:(-float(r['miss_margin']),r['course'],r['seed']))
    if not misses:
        prior=[r for file in sorted(Path('scores').glob('firstplan-*.csv')) for r in csv.DictReader(file.open())]
        assert len(prior)==len(SEEDS)*len(BASES)*128*len(CONDITIONS)
        misses=sorted([r for r in prior if float(r['speed'])==2. and int(r['gap'])==20 and r['result']=='3'],
                      key=lambda r:(-float(r['miss_margin']),r['course'],r['seed']))
    if not misses:
        held=[r for file in sorted(Path('scores').glob('staticpos-*.csv')) for r in csv.DictReader(file.open())]
        misses=sorted([r for r in held if float(r['speed'])==2. and int(r['gap'])==16 and r['result']=='3'],
                      key=lambda r:(-float(r['miss_margin']),r['course'],r['seed']))
    assert misses,'No misses even after freezing the gate motion.'
    failed=misses[len(misses)//2]
    out=[]
    for entry in cases+[failed]:
        w,net,p=components(entry['mode'],int(entry['seed']))
        c=replay(sim,w,net,p,entry)
        if entry==failed:
            j=int(entry['gates'])
            assert abs(c['crossings'][j][4]-float(entry['miss_margin']))<1e-5
        out.append(c)
    Path('cases.json').write_text(json.dumps(out,separators=(',',':')))
    c=out[0]
    print(c['policy'],c['seed'],c['start'],[z[0] for z in c['crossings']])
if __name__=='__main__':clips()
