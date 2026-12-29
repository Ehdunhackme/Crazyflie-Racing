"""Summarize retrospective estimates at different times to a crossing. Standard library only."""
import math,csv,collections
from pathlib import Path
BASE=Path('steering')
RATIOS=(0.,.25,.5,.75,1.)

def quant(values,p):
    t=p*(len(values)-1)
    i=math.floor(t)
    return values[i]+(values[math.ceil(t)]-values[i])*(t-i)

def conclusions():
    unique=set()
    bins=collections.defaultdict(list)
    absent=collections.Counter()
    missed=collections.Counter()
    with (BASE/'middle.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            j=int(r['offset'])
            ok=int(r['pass'])
            age=r['age']
            seen=int(r['views'])
            k=(r['rule'],r['seed'],r['course'],int(r['gate']),j)
            assert k not in unique
            unique.add(k)
            assert (float(r['clearance'])>=0)==bool(ok)
            assert (j-1)*.1-1.e-7<=float(r['horizon'])<=.1*j+1.e-7
            inside=int(r['inPair'])
            assert bool(inside)==(1<=int(r['count'])<=2)
            if not seen or not inside:
                absent[j,ok]+=1
                continue
            assert seen>0 and float(age)>=0.
            fy,fz,by,bz,usable=(float(r[n]) for n in ('fy','fz','by','bz','radius'))
            short=6<=seen<=12 and float(age)>=.4
            for t in RATIOS:
                d=math.hypot(fy+t*(by-fy),fz+t*(bz-fz))
                label=(d>usable-.10)
                bins[j,'all',ok,t].append((d,label))
                if short:bins[j,'short',ok,t].append((d,label))
                if not ok and j==7 and label:missed[k[:-1]]+=1
    assert all((sum([len(bins[j,'all',0,0.]),absent[j,0]])==14) for j in (4,7,11))
    lines=[]
    for (j,name,ok,t),pairs in sorted(bins.items()):
        values=sorted(d for d,_ in pairs)
        outside=sum(b for _,b in pairs)
        ref=bins[j,name,ok,0.]
        assert len(ref)==len(values)
        added=sum(u[1] and not z[1] for u,z in zip(pairs,ref,strict=True))
        removed=sum(z[1] and not u[1] for u,z in zip(pairs,ref,strict=True))
        assert outside==sum(b for _,b in ref)+added-removed
        lines.append([j,name,ok,t,len(values),math.fsum(values)/len(values),quant(values,.99),
                      outside,added,removed])
    return unique,absent,lines

if __name__=='__main__':
    unique,absent,lines=conclusions()
    print('All',len(unique),'not seen or outside first two',sorted(absent.items()))
    rows=[['offset','sample','pass','mix','n','mean_m','p99_m','out','new_out','new_in'],*lines]
    f=BASE/'center_counts.csv'
    if not f.exists():
        with f.open('x',newline='') as stream:csv.writer(stream).writerows(rows)
    else:
        with f.open(newline='') as stream:assert list(csv.reader(stream))==[list(map(str,line)) for line in rows]
    for z in lines:
        if z[0]==7:print(*z[:5],*[round(q*100.,2) for q in z[5:7]],*z[7:])
