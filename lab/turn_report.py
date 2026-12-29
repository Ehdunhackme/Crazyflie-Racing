"""Condense mid-approach errors from replayed development failures."""
from pathlib import Path
import csv,sys
import numpy as np

def report(path,dt=.55,verbose=True):
    rows={}
    with open(path) as f:
        for r in csv.DictReader(f):
            d={k:float(v) for k,v in r.items()}
            key=(int(d['seed']),int(d['base']),int(d['lane']))
            if key not in rows or abs(d['time_left']-dt)<abs(rows[key]['time_left']-dt):rows[key]=d
    print(path,'at',dt,'s to crossing,',len(rows),'misses')
    if not rows:return
    if verbose:
        print('seed lane gate margin recovery seen age vx depth range_err raw center aim q90 response')
    all_errors=[]
    for (seed,base,lane),d in rows.items():
        center=np.hypot(d['cy'],d['cz'])
        off=np.hypot(d['ey']-d['ty'],d['ez']-d['tz'])
        q=[d[k] for k in ['margin','missing','count','age','vx','dist','dx','raw_error']]+[center,d['aim_error'],d['q90'],off]
        if verbose:print(seed,lane,int(d['gate']),*(round(x,2) for x in q))
        all_errors.append(q)
    all_errors=np.array(all_errors)
    active=all_errors[:,2]>0
    print('distinct layouts',len({(b,i) for s,b,i in rows}),'unseen target',sum(~active))
    if active.any():print('medians for seen targets',np.median(all_errors[active],axis=0).round(3))
if __name__=='__main__':
    for name in sys.argv[1:]:
        for path in Path('turns').glob(name+'*.csv'):report(path)
