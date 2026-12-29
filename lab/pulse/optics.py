"""Read a selected controller's two rolling forecasts, after selection.

The geometry here is diagnostic. It only reads data that the controller
already issued in its 17-step preview. This pass checks its own predictions
against the actual nominal crossing times and offset errors in that preview.
The sensor, commands and poses must match the original replay exactly.
"""
import argparse,csv,json
from pathlib import Path
import torch
from bounded import capture
from fleet import Fleet
from world import load_world,weights
from spacing import geometry
from pilot import physics
from branches.track import PREVIEWS
from branches.student import innovation
from .lock import DIR,h,verify
from .controller import Option,pilot
from .start import dependencies
from .show import select
from tempo.layout import PILOT

RADIUS=.75
PLAN=PREVIEWS['common']

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def save(p,data):
    txt=json.dumps(data,allow_nan=False,separators=(',',':'))+'\n'
    if p.exists():assert p.read_text(encoding='utf8')==txt,p
    else:
        with p.open('x',encoding='utf8') as f:f.write(txt)

class Recorder:
    def __init__(self,sim,lane,seed):
        self.lib=sim.lib
        self.lane=lane
        self.net=load_world(weights(seed))
        self.log=[]
        self.estimate=None
        self.bias=None
    @torch.no_grad()
    def __call__(self,t,x,u,a,tape,live,flags):
        i=self.lane
        if not bool(live[i]):return
        assert len(self.log)==t and PLAN.depth and not PLAN.lens and PLAN.horizon==17
        if not t:self.bias=x.previous[i:i+1].clone()
        state=x.state[i:i+1].clone()
        self.bias=innovation(self.bias,state,self.estimate)
        self.estimate=physics(state,u[i:i+1],self.lib)
        s,bias=state,self.bias
        g=geometry(x.gates,x.history,x.passed,x.state,x.all_counts,blend=1.)[i:i+1].clone()
        pos=[s[0,:3].tolist()]
        locations=[g[0,:,:3].tolist()]
        # Repeat open-loop propagation with the already logged actor commands.
        # Leave both forecast gates at their original indices after crossing.
        for j in range(PLAN.horizon):
            if tape.states is not None:
                assert (s-tape.states[i:i+1,j]).abs().max()<4.e-6
            s=physics(s,tape.u[i:i+1,j],self.lib)
            s[:,:3]+=.05*PLAN.innovation*bias
            s[:,7:10]+=PLAN.innovation*bias
            bias=bias*.82
            g=self.net.step(g)
            pos.append(s[0,:3].tolist())
            locations.append(g[0,:,:3].tolist())
        records=[]
        for k in range(2):
            seen=bool(tape.seen[i,k]>.5)
            j=int(tape.interval[i,k])
            tau=float(tape.t[i,k])
            assert (j>=0)==(tau>0.)
            marker=None
            error=None
            if j>=0:
                assert seen and j<PLAN.horizon
                alpha=tau*10.-j
                assert -.0001<alpha<1.0001
                section=lambda left,right:[l+alpha*(r-l) for l,r in zip(left,right,strict=True)]
                marker=section(locations[j][k],locations[j+1][k])
                center=section(pos[j],pos[j+1])
                error=[marker[d]-center[d] for d in (1,2)]
                assert all(abs(a-b)<1.e-5 for a,b in zip(error,tape.err[i,k].tolist()))
                assert abs(marker[0]-center[0])<.0101
            records.append(dict(number=int(x.passed[i])+1+k,count=int(x.count[i,k]),seen=seen,
                age=float(tape.age[i,k]) if seen else None,eta=tau if j>=0 else None,
                now=locations[0][k] if seen else None,center=marker,offset=error,
                spread=float(tape.spread[i,k]) if j>=0 else None))
        self.log.append(dict(tick=t,first=records[0],second=records[1],
            nominal=tape.u[i,0].tolist(),plan=a[i].tolist(),applied=u[i].tolist(),
            pose=pos[0],speed=state[0,7:10].tolist(),forecast=pos,
            forward=bool(flags[i,1]),slow=bool(flags[i,2]),blocked=bool(flags[i,3]),
            changed=bool(flags[i,4]),steered=bool(flags[i,6])))

def checked(clip,log):
    assert len(clip['commands'])==len(log)==len(clip['images'])
    left=clip['start']
    for tick,(entry,im) in enumerate(zip(log,clip['images'],strict=True)):
        assert tick==entry['tick'] and sum(j//10 for j in im)==112*84
        assert max(abs(x-y) for x,y in zip(clip['commands'][tick],entry['applied']))<1.e-6
        assert max(abs(x-y) for x,y in zip(clip['rows'][tick][1:4],entry['pose']))<5.e-6
        assert int(clip['rows'][tick][15])+1==entry['first']['number']
        entry['camera']=im
        if left<=tick<left+clip['span']:
            assert im==[94080]
        if im==[94080]:
            for k in ('first','second'):
                y=entry[k]
                if y['age'] is not None:assert y['age']>.09
    return sum(r['first']['eta'] is not None for r in log)

def run(sim,spec,e):
    recorder=Recorder(sim,e['lane'],e['seed'])
    fn=pilot(spec,e['seed'],trace=recorder)
    name='pulse'
    assert e['primary']==name
    old=capture.LABELS.copy()
    try:
        capture.LABELS[name]=e['titles'][name]
        clip=capture.record(sim,fn,name,e['base'],e['lane'],e['seed'],e['speed'],e['gap'])
    finally:
        capture.LABELS.clear()
        capture.LABELS.update(old)
    n=checked(clip,recorder.log)
    group=recorder.log[e['start']:e['start']+e['gap']]
    data=dict(course=clip['seed'],seed=clip['policy'],start=e['start'],span=e['gap'],
        radius=RADIUS,clock=.1,frames=recorder.log)
    print('matched',len(recorder.log),'camera frames,',n,'nominal crossings,',
          sum(t['first']['center'] is not None for t in group),'in the blackout',flush=True)
    return data,clip

def fixture(sim):
    # A development flight, independent of ranking, for renderer regression tests.
    assert h(sim.lib._name)==verify('training')['simulator']
    with Path('tempo/development/62/flights.csv').open(newline='') as f:
        row=next(r for r in csv.DictReader(f) if int(r['base'])==PILOT[0] and r['pilot']=='learned')
    assert int(row['gates'])==8
    b=PILOT[0]
    lane=(int(row['course'])-b)//7211
    from course import starts
    d=dict(primary='pulse',base=b,lane=lane,seed=62,speed=2.,gap=16,start=int(starts(b)[lane]),
           titles={'pulse':'Development flight'})
    data,clip=run(sim,Option(),d)
    assert clip['seed']==int(row['course']) and clip['motion'][-1][15:17]==[8,1]
    assert round(clip['motion'][-1][0]*1000)==int(row['time_ms'])
    save(Path('optics-development.json'),data)
    save(Path('pilot-scene.json'),clip)

def logged(sim,miss=False):
    manifest=dependencies(sim)
    folder=DIR/('miss' if miss else 'demo')
    if miss and not folder.exists():
        assert select(manifest,True) is None
        return
    e=read(folder/'example.json')
    assert e==select(manifest,miss)
    spec=Option(**manifest['plans']['pulse']['spec']['pulse'])
    data,clip=run(sim,spec,e)
    path=folder/'pulse.json'
    capture.confirm(clip,e['records']['pulse'])
    assert read(path)==clip
    data.update(replay=h(path),test=h(DIR/'test.json'))
    save(DIR/('optics-'+folder.name+'.json'),data)
    print('same command, mask, trajectory and crossings for',e['course'])

if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--miss',action='store_true')
    a=p.parse_args()
    if a.fixture:fixture(Fleet())
    else:logged(Fleet(),a.miss)
