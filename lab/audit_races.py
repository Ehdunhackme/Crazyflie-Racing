"""Recount the race summary with Python 3.11+ alone, without loading a checkpoint.

Run this in the extracted experiments folder. Recomputing the statistical
intervals is a separate step in reproduce.py. This check uses only raw starts
to reconstruct the point estimates, pairings, failures, and time percentiles.
"""
import csv,hashlib,math,statistics as stats
from collections import defaultdict
from pathlib import Path

def key(panel,name,speed,gap):
    return panel,name,float(speed) if speed!='original' else 0.,round(float(gap)*10)

def group(panel,name):
    if panel=='verification':return 'verification'
    if panel.startswith('swing_'):return 'excursions'
    if panel=='long_blackout':return 'blackout'
    return 'scores'

def rows(folder,name):
    paths=(sorted(Path().glob('dreamer-6[2-6]/scores.csv')) if name=='dreamer'
           else sorted(Path(folder).glob(name+'-*.csv')))
    assert len(paths)==(1 if name=='stock' else 5),(folder,name,paths)
    groups=defaultdict(dict)
    for path in paths:
        with path.open(newline='',encoding='utf8') as f:
            for row in csv.DictReader(f):
                assert row['mode']==name
                v,z=float(row['speed']),int(row['gap'])
                k=(int(row['seed']),int(row['course']),int(row['start']))
                val=(int(row['gates']),int(row['result']),float(row['time']),float(row['x']))
                assert (val[1]==1)==(val[0]==8)
                assert 0<val[2]<=20.001 and 0<=val[0]<=8 and val[1] in range(1,5)
                assert abs(val[2]*200-round(val[2]*200))<1.e-4
                part={'scores':'main','verification':'verification','blackout':'long_blackout'}.get(folder)
                if part is None:part='swing_'+format(float(row['scale']),'.1f')+'x'
                dst=groups[part,name,v,z]
                assert k not in dst
                dst[k]=val
    return groups

def check(raw,report,ref):
    def near(k,num):
        if num is None:assert not report[k],(k,report[k])
        else:assert math.isclose(float(report[k]),num,rel_tol=1.e-8,abs_tol=1.e-8),(k,report[k],num)
    seeds={s for s,_,_ in raw}
    n=len(raw)
    near('runs_per_layout',len(seeds))
    near('starts',n)
    near('total_gates',sum(x[0] for x in raw.values()))
    near('mean_gates',stats.fmean(x[0] for x in raw.values()))
    times=sorted(x[2] for x in raw.values() if x[1]==1)
    q=math.ceil(.9*n)
    near('finishes',len(times))
    near('finish_pct',100*len(times)/n)
    near('mean_finisher_time_s',stats.fmean(times) if times else None)
    near('mean_finisher_speed_m_s',stats.fmean(x[3]/x[2] for x in raw.values() if x[1]==1) if times else None)
    near('t90_s',times[q-1] if q<=len(times) else None)
    for code,k in enumerate(['out_of_bounds','missed_gate','timeout'],2):near(k,sum(x[1]==code for x in raw.values()))
    if len(seeds)==1:raw={(s,c,t):raw[0,c,t] for s,c,t in ref}
    assert raw.keys()==ref.keys()
    if report['controller']=='refined':return
    delta=[x[2]-raw[k][2] for k,x in ref.items() if x[1]==raw[k][1]==1]
    near('paired_finishes',len(delta))
    near('paired_time_diff_s',stats.fmean(delta) if delta else None)

def main():
    if not __debug__:raise RuntimeError('Use ordinary Python so that checks are enabled.')
    checksum=Path('SHA256SUMS')
    if checksum.is_file():
        for line in checksum.read_text().splitlines():
            h,name=line.split('  ',1)
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,name
    with Path('race-results.csv').open(newline='') as f:races=list(csv.DictReader(f))
    expected={key(r['panel'],r['controller'],r['gate_peak_m_s'],r['blackout_s']):r for r in races}
    assert len(races)==len(expected)
    counts=0
    pairs=sorted({(group(p,n),n) for p,n,_,_ in expected})
    reference={}
    for folder in sorted({f for f,_ in pairs}):
        for (p,n,v,z),d in rows(folder,'refined').items():reference[p,v,z]=d
    for folder,name in pairs:
        for k,data in rows(folder,name).items():
            panel,_,v,z=k
            if k not in expected:
                assert panel=='long_blackout' and z<=20
                continue
            check(data,expected.pop(k),reference[panel,v,z])
            counts+=len(data)
    assert not expected,tuple(expected)
    print('Recomputed',len(races),'rows and',counts,'starts from individual flight records.')
    print('Primary condition, 2 m/s and 1.6 s blackout')
    for r in races:
        if key(r['panel'],r['controller'],r['gate_peak_m_s'],r['blackout_s'])[2:]!=(2.,16) or r['panel']!='main':continue
        print(f"{r['controller']:<17} {float(r['mean_gates']):.4f} gates  {r['finishes']:>4}/{r['starts']:<4}  T90 {r['t90_s'] or 'NA'}")
if __name__=='__main__':main()
