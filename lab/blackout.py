"""Blackout stress test. Keep the original starts and make the same outage longer.

The callback observes detections and copies the action after it has been chosen.
It supplies nothing to the controller. Analyze each crossing with the information
available just before it. Re-runs of the 1.6 and 2.0 s panels are parity checks.
"""
import argparse,csv,hashlib,math
from pathlib import Path
import numpy as np
from course import HEADER,BASES,SEEDS,emit,starts
from variants import RANKED,MAPPING
from report import LAYOUTS,L,Paired,Trials,read,write

STEPS=(16,20,24,28,32,40)
NOMINAL=('refined',*RANKED.values(),'firstplan')
BACKUP=dict(zip(('recover','recoverppo','recovermotion'),NOMINAL[:-1]))
MODELS=(*NOMINAL,*BACKUP)
EXTRA=['prefix','during','no_sight','no_sight_failed','sighted_failed','no_sight_start','last_seen_ticks','braking_steps','state_gap','command_gap','frame_changes']

def capture(sim,w,net,p,base,span,mode,seed,audit):
    from racer import deploy,hits,C
    sim.lib.set_gate_speed(C.c_double(2.))
    first=starts(base)
    # t=0 is the observation before the first control. A crossing exactly on
    # a control boundary belongs to the preceding command.
    images=[]
    # Before the first camera resumes anywhere in the batch each command
    # should be identical. Afterwards different numbers of simultaneous
    # detections can change BLAS rounding even on still-blind lanes. Record
    # the worst discrepancy through each lane's own first possible restore.
    common=int(first.min())+STEPS[0]
    limit=int(first.max())+STEPS[0]
    tape=np.zeros((limit,len(first),28),np.float32)
    prefix=[hashlib.sha256() for _ in range(len(first))]
    lanes=np.arange(len(first))
    def callback(t,s,g,u,k,live,act):
        fresh=sim.dump().numpy()[:,22::6].astype(bool)
        active=live.numpy()
        fresh[~active]=False
        assert not fresh[(first<=t)&(t<first+span)].any()
        images.append(fresh)
        initial=active&(t<common)
        state=s.numpy();cmd=act.numpy()
        if t<limit:
            tape[t,:,:17]=state
            tape[t,:,17:20]=cmd
            tape[t,:,20:]=fresh
        for i in lanes[initial]:
            prefix[i].update(state[i].tobytes())
            prefix[i].update(cmd[i].tobytes())
        # The observation flag is the one used by the actual policy.
        if active.any():
            idx=lanes[active];j=k.numpy()[idx]
            seen=np.asarray(images)[:,idx,j].any(0)
            assert np.array_equal(seen,g.numpy()[idx,0,-2]>0)
    braking=np.zeros(128,dtype=int)
    if mode in BACKUP:
        from reserve import flight
        from dev_reserve import METHODS
        import racer,json
        source=BACKUP[mode]
        cfg=racer.choice(MAPPING[source][0]) if source in MAPPING else racer.choice()
        if base in BASES:
            params=METHODS[json.loads(Path('backup.json').read_text())['name']]
        else:params=METHODS['recover']
        trace=[]
        flight(sim,w,net,base,first,np.full(128,span),p,cfg,params,callback=callback,trace=trace)
        # Ignore vectorized calls on lanes after their terminal transition.
        commands=np.ceil(sim.meta[:,3]*10.-1.e-8).astype(int)
        braking=(np.stack(trace)&(np.arange(len(trace))[:,None]<commands)).sum(0)
    else:deploy(sim,w,net,base,.12,first,np.full(128,span),p,mode=mode,callback=callback)
    if span==STEPS[0]:
        audit[base]=tape
    assert np.array_equal(tape[:common],audit[base][:common])
    before=np.arange(limit)[:,None]<first[None,:]+STEPS[0]
    gap=np.where(before[:,:,None],np.abs(tape-audit[base]),0.)
    assert np.isfinite(gap).all()
    fresh=np.stack(images)
    output=[]
    class Collector:
        def writerow(self,item):output.append(item)
    emit(Collector(),sim,mode,seed,base,2.,span)
    for i,crossings in enumerate(hits(sim)):
        during=unseen=unseen_fail=seen_fail=0
        ages=[]
        begin=first[i];end=begin+span
        for gate,(t,dy,dz,radius,margin) in enumerate(crossings):
            if t<=0:continue
            tick=math.ceil(t*10-1e-8)-1
            if not begin<=tick<end:continue
            during+=1
            obs=np.flatnonzero(fresh[:tick+1,i,gate])
            if len(obs):
                assert obs[-1]<begin
                ages.append(str(tick-int(obs[-1])))
                seen_fail+=int(margin<0)
            else:
                ages.append('x')
                unseen+=1
                unseen_fail+=int(margin<0)
        assert unseen_fail+seen_fail<=1
        if unseen_fail+seen_fail:assert output[i][6]==3
        output[i].extend([prefix[i].hexdigest()[:20],during,unseen,unseen_fail,seen_fail,int(unseen>0),'.'.join(ages),int(braking[i]),
            float(gap[:,i,:17].max()),float(gap[:,i,17:20].max()),int(gap[:,i,20:].sum())])
    return output

def run(mode,seed,preview=False):
    import racer
    if preview and not Path('chosen.json').is_file():
        # Development smoke test only. Never write under blackout/.
        from trial import CANDIDATES
        racer.choice=lambda *a:CANDIDATES['tabrapid']
    sim=racer.Fleet()
    w,a,p=racer.components(BACKUP.get(mode,mode),seed)
    audit={}
    if preview:
        samples=[capture(sim,w,a,p,1140000000,z,mode,seed,audit) for z in (16,40)]
        assert [r[11] for r in samples[0]]==[r[11] for r in samples[1]]
        for s in samples:print('dev',np.array([r[12:17] for r in s]).sum(0),'deltas',np.array([r[-3:] for r in s]).max(0))
        return
    out=Path('blackout')
    out.mkdir(exist_ok=True)
    dest=out/f'{mode}-{seed}.csv'
    if dest.is_file():
        assert sum(1 for _ in dest.open())==1+len(STEPS)*L
        return
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        log=csv.writer(f);log.writerow(HEADER+EXTRA)
        all_prefixes=[]
        for z in STEPS:
            prefixes=[]
            for base in BASES:
                rows=capture(sim,w,a,p,base,z,mode,seed,audit)
                prefixes.extend(r[11] for r in rows)
                log.writerows(rows)
                f.flush()
            if all_prefixes:assert prefixes==all_prefixes
            else:all_prefixes=prefixes
    dest.with_suffix('.tmp').replace(dest)
    print('blackout',mode,seed,'complete',flush=True)

def validate(name):
    groups={z:[] for z in STEPS}
    for seed in SEEDS:
        rows=read(f'blackout/{name}-{seed}.csv')
        assert len(rows)==len(STEPS)*L
        main=read(f'scores/{BACKUP.get(name,name)}-{seed}.csv')
        for i,z in enumerate(STEPS):
            part=rows[i*L:(i+1)*L]
            assert [(int(r['course']),int(r['start'])) for r in part]==LAYOUTS
            assert [r['prefix'] for r in part]==[r['prefix'] for r in rows[:L]]
            assert all(float(r['speed'])==2. and int(r['seed'])==seed and int(r['gap'])==z and r['mode']==name for r in part)
            if z in (16,20) and name not in BACKUP:
                original=[r for r in main if float(r['speed'])==2. and int(r['gap'])==z]
                assert [{k:r[k] for k in HEADER} for r in part]==original,(name,seed,z)
            for r in part:
                assert 0<=int(r['braking_steps'])<=200
                if name not in BACKUP:assert int(r['braking_steps'])==0
                stamps=r['last_seen_ticks'].split('.') if r['last_seen_ticks'] else []
                assert len(stamps)==int(r['during'])
                assert all(v=='x' or 0<int(v)<200 for v in stamps)
                assert stamps.count('x')==int(r['no_sight'])
                assert int(r['no_sight_start'])==int('x' in stamps)
                assert int(r['no_sight_failed'])+int(r['sighted_failed'])<=int(r['result']=='3')
                if int(r['no_sight_failed']):assert stamps[-1]=='x'
                if int(r['sighted_failed']):assert stamps[-1]!='x'
            groups[z].extend(part)
    return {z:Trials(name,group) for z,group in groups.items()}

def detail(trial):
    def total(key):return sum(int(r[key]) for r in trial.rows)
    out={k:total(k) for k in EXTRA[1:6]}
    out.update({k:max(float(r[k]) for r in trial.rows) for k in EXTRA[-3:]})
    out['braked']=sum(int(r['braking_steps'])>0 for r in trial.rows)
    out['sighted']=out['during']-out['no_sight']
    out['survived']=sum(int(r['no_sight_start']) for r in trial.rows if r['result']=='1')
    out['passed']=out['during']-out['sighted_failed']-out['no_sight_failed']
    return out

def summarize():
    assert len(MODELS)==7 and len(set(MODELS))==7
    values={k:validate(k) for k in MODELS}
    paired=Paired()
    out=[]
    for z in STEPS:
        a={k:t[z] for k,t in values.items()}
        base=a['refined']
        out.append(dict(gap=z/10,speed=2.,scores={k:dict(t.stats(),view=detail(t)) for k,t in a.items()},
            paired={k:paired.compare(base,t) for k,t in a.items() if k!='refined'},
            backup={k:paired.compare(a[k],a[ref]) for k,ref in BACKUP.items()},
            versus16={k:paired.compare(t,values[k][16]) for k,t in a.items()}))
        print('duration',z,[(k,int(t.ok.sum()),detail(t)['no_sight_start']) for k,t in a.items()])
    write('blackout.json',dict(names=list(MODELS),backup=BACKUP,rows=out))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--methods',nargs='+',choices=MODELS)
    ap.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    if args.preview:
        run('refined',62,True)
        run('recover',62,True)
    else:
        assert Path('frozen.json').is_file()
        if args.methods:
            for mode in args.methods:
                for seed in args.seeds:run(mode,seed)
        else:summarize()
