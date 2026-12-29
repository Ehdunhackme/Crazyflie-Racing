"""Explain the previously locked round of racing, after retiring those layouts."""
import csv
import argparse
from pathlib import Path
import miss_trace
from racer import deploy,Fleet
from course import PILOT_BASES,SEEDS
from collections import defaultdict

def explain(fast_only,dev):
    miss_trace.control=deploy
    sim=Fleet()
    header='actor,seed,base,lane,gate,miss_s,margin,start,time,order,count,stale_s,vx,dist,dx,dy,dz,point_y,point_z,ux,uy,uz'
    path=Path('dev-gap.csv' if dev else 'dev-main.csv' if fast_only else 'dev-old.csv')
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header.split(',')+['speed','gap'])
        for seed in SEEDS:
            src=Path(f'earlier/scores/refined-{seed}.csv')
            if dev:
                groups={(b,2.,20):None for b in (1150000000,1152000000,1154000000,1156000000)}
                if seed not in (62,65):continue
            else:
                groups=defaultdict(list)
                for r in csv.DictReader(src.open()):
                    if int(r['result'])!=3:continue
                    if fast_only and (float(r['speed'])!=2. or int(r['gap'])!=16):continue
                    b=max(base for base in PILOT_BASES if base<=int(r['course']))
                    groups[b,float(r['speed']),int(r['gap'])].append(r)
            for (base,speed,span),cases in groups.items():
                got=list(miss_trace.inspect(sim,base,speed,'firstplan',seed,span=span))
                if cases is not None:
                    expected={(int(x['course']),int(x['gates'])+1) for x in cases}
                    actual={(base+row[3]*7211,row[4]) for row in got}
                    assert actual==expected,(actual,expected)
                for row in got:writer.writerow([*row,speed,span])
                f.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--tuning',action='store_true')
    a=p.parse_args()
    explain(not a.full,a.tuning)
