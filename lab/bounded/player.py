"""Offline, synchronized inspection of a single common race."""
from argparse import ArgumentParser
from pathlib import Path
from html import escape
import json
import numpy as np
from .capture import DEST,DIR,confirm,record,setup,Fleet,torch,LABELS
from .split import DEV

def read(p):return Path(p).read_text(encoding='utf8')

def load():
    ex=json.loads(read(DIR/'example.json'))
    runs=[]
    for name,r in ex['records'].items():
        p=DEST/f'{name}.json'
        clip=json.loads(read(p))
        confirm(clip,r)
        assert clip['label']==LABELS[name]
        runs.append(clip)
    return runs,ex

def packed(runs):
    longest=max(runs,key=lambda c:len(c['motion']))
    gate=np.array(longest['motion'])[:,17:]
    keys=['seed','policy','start','span','speed']
    out=[]
    for r in runs:
        assert all(r[k]==longest[k] for k in keys)
        assert len(r['images'])==(len(r['motion'])+18)//20
        assert np.array_equal(np.array(r['motion'])[:,17:],gate[:len(r['motion'])])
        assert np.array_equal(r['motion'][0],longest['motion'][0])
        assert r['images'][0]==longest['images'][0]
        assert all(sum(v//10 for v in xs)==112*84 for xs in r['images'])
        assert all(z==[112*84*10] for z in r['images'][r['start']:r['start']+r['span']])
        out.append({**{k:r[k] for k in [*keys,'images','label','controller','crossings']},
                    'motion':[row[:17] for row in r['motion']]})
    dump=lambda o:json.dumps(o,separators=(',',':'),allow_nan=False)
    return ('const planes='+dump(out)+',rings='+dump(gate.tolist())+';\n'
            'for(const c of planes){c.motion.forEach((p,i)=>p.push(...rings[i]));c.tracking=[]}')

def page(runs,output,origin):
    assert len(runs)>=2 and len(set(x['label'] for x in runs))==len(runs)
    main=runs[0]
    info=f"Course {main['seed']}, policy seed {main['policy']}. Peak lateral gate speed {main['speed']:g} m/s. Camera off from {main['start']/10:.1f} to {(main['start']+main['span'])/10:.1f} s."
    if not main['span']:info=info.split(' Camera off')[0]+' No forced blackout.'
    p=read('assets/view.htm')
    style=read('assets/hall.css')+'\n'+read('bounded/pair.css')
    p=p[:p.index('<link rel="stylesheet"')]+f'<style>{style}</style></head><body>'
    p=p.replace('Sightline / Crazyflie flight test','Crazyflie · Same race, two pilots')
    def pick(k,selected):
        items=''.join(f'<option value="{i}"'+(' selected' if i==selected else '')+'>'+escape(r['label'])+'</option>' for i,r in enumerate(runs))
        side=['left','right'][k]
        return f'<div><label class="label" for="{side}">{side.title()} pilot</label><select id="{side}">{items}</select><output id="read{k}" class="result"></output></div>'
    def sensor(i):
        return f'<div><h3 id="name{i}"></h3><canvas aria-labelledby="name{i}" id="sensor{i}" width="112" height="84"></canvas><p id="view{i}"></p></div>'
    station=read('assets/view.htm').split('<div class="station">')[1].split('<div id="readings">')[0]
    station=station.replace('3D training course.','Synchronized flight comparison.').replace('max="2000"','max="4000"')
    p+=f"""
<header><h1>Crazyflie<span> · One course, two pilots</span><span class="short"> racing</span></h1><button id="info">About this race</button></header>
<main class="layout">
<div id="station" class="station">
<div class="pilots">{pick(0,0)}{pick(1,1)}</div>
{station}
<p id="lead"></p><span id="land" role="status" class="hide"></span>
<details id="splits">
<summary>Gate times and clearance</summary>
<p>Pick a gate to pause at the later crossing. The second number is the space left after allowing 10 cm for the drone. A negative value means a miss.</p>
<table aria-label="Time and clearance at each gate">
  <thead><tr><th scope="col">Gate</th><th scope="col" id="sleft">Left</th><th scope="col" id="sright">Right</th></tr></thead>
  <tbody id="times"></tbody>
</table>
</details>
</div>
<aside>
<div class="tools">
  <div><label for="angle">View</label>
  <select id="angle"><option value="chase">Chase</option><option value="pilot">Onboard</option><option value="wide">Trackside</option><option value="orbit">Orbit</option></select></div>
  <button id="jump">Replay the gap</button>
</div>
<div class="views">
<h2>Camera masks · 112 × 84</h2>
<div class="cameras">{sensor(0)}{sensor(1)}</div>
<p>Change either pilot to compare at the same instant. Drag the scene to orbit both drones.</p>
</div>
</aside>
</main>
<dialog id="notes"><button id="close">Close</button>
<h2>About this race</h2>
<p>{escape(info)}</p>
<p>{escape(origin)} The simulation runs at 200 Hz. Every pilot starts with the same pose, gates and wind. Once they steer differently, they see different images. All have access to the simulated vehicle state and the gate counter.</p>
<p>The orange ring is the next target. The masks are the sensor frames recorded at 10 Hz. The camera loses another 12% of frames at random. A blank frame can also mean no gate was visible.</p>
<p>Both replays use the same clock. The lead refers to the last gate both pilots cleared. I interpolate the crossing within a 5 ms step. The finish time above each view is the end of the step. Each replay stops at its final recorded MuJoCo pose.</p>
</dialog>
<noscript>Enable JavaScript to view the two flights.</noscript>"""
    three='/*'+read('assets/THREE-LICENSE.txt')+'*/\n'+read('assets/three.min.js')
    drone='/*'+read('assets/CRAZYFLOW-LICENSE.txt')+'*/\n'+read('assets/cad.js')
    source=[three,drone,read('assets/gray.js'),packed(runs),read('bounded/player.js')]
    p+=''.join('<script>\n'+v+'\n</script>' for v in source)+'</body></html>'
    assert p.count('<script>')==p.count('</script>')==5
    output.write_text(p,encoding='utf8')
    print(output.name,output.stat().st_size,'bytes for',len(runs),'controllers')

def local(methods,b,seed,v,q):
    sim=Fleet()
    out=[]
    for role in methods:
        assert role in LABELS and role!='dreamer'
        fn=setup(role,seed)
        result=fn(sim,b,v,q)
        trace=record(sim,fn,role,b,0,seed,v,q)
        assert np.array_equal(result,sim.meta)
        print(role,int(result[0,2]),round(float(result[0,3]),4))
        out.append(trace)
    return out

def main():
    torch.set_num_threads(1)
    p=ArgumentParser()
    p.add_argument('--film',action='store_true',help='Rebuild the locked example from stored 200 Hz traces')
    p.add_argument('--test',action='store_true',help='Run a development regression with three original controllers')
    p.add_argument('--layout',type=int,default=101)
    p.add_argument('--gap',type=float,default=1.6)
    p.add_argument('--speed',type=float,default=2.)
    p.add_argument('--seed',type=int,choices=range(62,67),default=62)
    p.add_argument('--modes',nargs='+',choices=list(LABELS),default=['joint','ppoactor','bpttactor','mpc','boxjoint'])
    p.add_argument('--out',type=Path,default=Path('compete.html'))
    args=p.parse_args()
    if args.out.suffix.lower()!='.html' or args.out.exists() or args.out.is_symlink():
        p.error('Specify a new .html filename with --out')
    if args.film:
        traces,data=load()
        info=(f"I picked the flight at rank {data['rank']:,} of {data['candidates']:,} finishes by "
              f"{traces[0]['label']}, sorted by time. I then replayed every other controller on that start.")
    elif args.test:
        traces=local(['previous','ppoactor','mpc'],DEV[0],62,2.,16)
        info='An unscored development layout.'
    else:
        if not 0<=args.layout<1000000 or not .5<=args.speed<=2.5 or not 0<=args.gap<=4. or abs(args.gap*10-round(args.gap*10))>1.e-6:
            p.error('Use layout 0–999999, speed 0.5–2.5 and a gap of 0–4 s in tenths of a second.')
        if 'dreamer' in args.modes or len(set(args.modes))<2 or len(set(args.modes))!=len(args.modes):
            p.error('Choose at least two distinct CPU controllers. Dreamer requires its separate JAX environment.')
        traces=local(args.modes,1980000000+args.layout,args.seed,args.speed,round(10*args.gap))
        info='A scratch layout generated locally, outside the confirmation sample.'
    page(traces,args.out,info)
if __name__=='__main__':main()
