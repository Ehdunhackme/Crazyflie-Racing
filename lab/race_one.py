"""Fly a new course with three controllers. Generate a self-contained HTML replay.

Use after extracting the experiments and policies and building the simulator.
The layout, peak gate speed, start, duration and controller seed are CLI inputs.
This runner never writes benchmark rows, selectors or checkpoints.
"""
from pathlib import Path
import argparse,os

def ticks(s):
    try:n=round(float(s)*10)
    except (ValueError,OverflowError) as exc:
        raise argparse.ArgumentTypeError('enter a finite duration in seconds') from exc
    if abs(float(s)-.1*n)>1.e-6:raise argparse.ArgumentTypeError('use steps of 0.1 s')
    return n

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout',type=int,default=101,help='course number from 0 to 999999')
    p.add_argument('--speed',type=float,default=2.,help='peak lateral gate speed in m/s, from 0.5 to 2.5')
    p.add_argument('--start',type=ticks,default=32,metavar='SECONDS',help='begin the outage between 1.8 and 4.4 s')
    p.add_argument('--gap',type=ticks,default=16,metavar='SECONDS',help='blackout duration from 0.1 to 4.0 s')
    p.add_argument('--seed',choices=range(62,67),default=62,type=int)
    p.add_argument('--out',type=Path,help='new HTML filename (optional)')
    args=p.parse_args()
    if not 0<=args.layout<1000000:p.error('layout out of range')
    if not .5<=args.speed<=2.5:p.error('speed out of range')
    if not 18<=args.start<=44 or not 1<=args.gap<=40:p.error('blackout timing out of range')
    output=(args.out or Path(f'race-{args.layout}-{args.seed}-{args.speed:g}-{args.start}-{args.gap}.html')).absolute()
    if output.suffix.lower()!='.html' or output.exists() or output.is_symlink():
        p.error('choose a new .html path with --out')
    if not output.parent.is_dir():p.error('output folder does not exist')
    root=Path(__file__).resolve().parent
    os.chdir(root)
    if not (root/'chosen.json').exists() or not (root/'backup.json').exists():
        p.error('missing the selected controller configuration')
    for v in ('FILTER_WIDTH','FILTER_WEIGHTS','PATHWAY'):os.environ.pop(v,None)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('RACE_DLL',str(root/('race.dll' if os.name=='nt' else 'race.so')))
    from save_cases import Fleet,replay,components
    from render import viewer
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sim=Fleet()
    runs=[]
    for mode,label in (('refined','Joint + plan'),('staticpos','Hold last sighting'),('recover','Recovery')):
        entry=dict(mode=mode,seed=args.seed,course=1970000000+args.layout,start=args.start,
                   gap=args.gap,speed=args.speed)
        clip=replay(sim,*components('refined',args.seed),entry,custom=True)
        runs.append(clip)
        final=clip['motion'][-1]
        status=['','finish','left course','miss','time limit'][int(final[16])]
        print(f'{label:19s} {int(final[15])}/8 gates at {final[0]:.3f} s ({status})',flush=True)
        for frame in clip['images'][args.start:args.start+args.gap]:
            assert frame==[112*84*10]
    base,held,backup=runs
    first=20*args.start+1
    assert base['images'][:args.start]==held['images'][:args.start]
    assert base['motion'][:first]==held['motion'][:first]
    for alt in (held,backup):
        end=min(len(base['motion']),len(alt['motion']))
        assert np.array_equal(np.array(base['motion'][:end])[:,17:],np.array(alt['motion'][:end])[:,17:])
    viewer([base],held,[base,backup],output,custom=True)
    print('Open',output)

if __name__=='__main__':main()
