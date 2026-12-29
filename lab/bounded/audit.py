"""Verify the headline and all paired counts. Python standard library only.

Run as 'python -m bounded.audit' at the experiment root. All the summaries
below are rebuilt from the unrounded gate counts and exact time ticks. This
audit does not import either the training code or the scoring functions.
"""
from pathlib import Path
from math import isclose
import csv,hashlib,json,sys

HERE=Path(__file__).parent
ROOT=HERE.parent
def read(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))

def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for x in iter(lambda:f.read(256*1024),b''):h.update(x)
        return h.hexdigest()

def eq(a,b,context=''):
    if type(a) in (float,int) and type(b) in (float,int):
        if isclose(a,b,abs_tol=1.e-9,rel_tol=1.e-10):return
    if a!=b:raise ValueError((context,a,b))

def average(a):
    return sum(a)/len(a) if a else None

def q90(times,n):
    k=(9*n+9)//10-1
    return sorted(times)[k] if len(times)>k else None

def ingest(mode,settings,seeds,order):
    modules=[[] for _ in settings]
    keys='mode,seed,course,speed,gap,start,result,gates,time,x,miss_margin'.split(',')
    for seed in seeds:
        name=f'races/{mode}-{seed}'
        source=HERE/(name+'.csv')
        marker=read(name+'.json')
        eq(digest(source),marker['digest'])
        eq((mode,seed),(marker['mode'],marker['seed']))
        steps=0
        with source.open(newline='') as f:
            rows=csv.reader(f)
            eq(next(rows),keys)
            for ix,(v,outage) in enumerate(settings):
                for track,cut in order:
                    a,b,c,d,e,z,r,k,t,x,w=next(rows)
                    eq((a,int(b),int(c),float(d),int(e),int(z)),(mode,seed,track,v,outage,cut))
                    label,passed,time=int(r),int(k),float(t)
                    ticks=round(time*200)
                    eq(time,ticks/200)
                    if not 0<ticks<=4000 or not 0<=passed<=8 or label not in (1,2,3,4):raise ValueError(name)
                    eq(passed==8,label==1)
                    eq(w!='',label==3)
                    if w and not float(w)<=0:raise ValueError(name)
                    if label==4:eq(ticks,4000)
                    steps+=(ticks+19)//20
                    modules[ix].append((passed,label,time,float(x)/time))
            eq(next(rows,None),None)
        eq(marker['decisions'],steps)
    return modules

def audit_margins(data,g,layouts):
    times=[t for _,l,t,_ in data if l==1]
    speeds=[v for _,l,_,v in data if l==1]
    count=sum(x[0] for x in data)
    done=len(times)
    ids={i%layouts for i,x in enumerate(data) if x[1]!=1}
    for key,expected in [('finished',done),('total',count),('n',len(data)),('gates',count/len(data)),
                         ('pct',100*done/len(data)),('seconds',average(times)),('forward',average(speeds)),
                         ('t90',q90(times,len(data)))]:eq(g[key],expected,key)
    eq(g['byCourse']['anyFailure'],len(ids))
    eq(g['perSeed'],[sum(x[1]==1 for x in data[j:j+layouts]) for j in range(0,len(data),layouts)])
    for code,k in enumerate(('finished','bounds','missed','timeout'),1):
        eq(g[k],sum(x[1]==code for x in data))

def audit_delta(data,rival,g):
    d=[]
    wins=losses=delta=0
    for a,b in zip(data,rival,strict=True):
        left,right=a[1]==1,b[1]==1
        wins+=int(left and not right)
        losses+=int(right and not left)
        if left and right:d.append(a[2]-b[2])
        delta+=a[0]-b[0]
    for k,v in [('gates',delta/len(data)),('finish',100*(wins-losses)/len(data)),('delta',average(d)),
                ('won',wins),('lost',losses),('both',len(d)),('ties',d.count(0.)),('faster',sum(y<0 for y in d))]:
        eq(g[k],v,k)

def audit_deadlines(g,primary,main,n):
    from math import comb
    from fractions import Fraction
    eq(g['method'],main)
    eq(g['at'],8.)
    eq(g['times'],[7.,7.5,8.,8.5])
    eq(g['starts'],n*5)
    sets={}
    for m,rows in primary.items():
        counts=[sum(label==1 and t<=d for _,label,t,_ in rows) for d in g['times']]
        eq(g['finishedBy'][m],counts)
        times=[t if label==1 else 1.e9 for _,label,t,_ in rows]
        sets[m]={j for j in range(n) if max(times[j::n])<=8}
    a=sets[main]
    eq(set(primary)-{main},set(g['allFits']))
    chances=[]
    for m,row in g['allFits'].items():
        b=sets[m]
        w,l=len(a-b),len(b-a)
        eq([row[k] for k in ('n','left','right','wins','losses')],[n,len(a),len(b),w,l])
        delta=g['finishedBy'][main][2]-g['finishedBy'][m][2]
        eq(row['allStartsPctDelta'],100*delta/(5*n))
        k=w+l
        p=Fraction(sum(comb(k,i) for i in range(k+1) if abs(2*i-k)>=abs(w-l)),2**k)
        assert abs(Fraction(row['p'])/p-1)<1.e-8
        chances.append((p,m))
    prev=0
    for index,(p,m) in enumerate(sorted(chances)):
        prev=max(prev,min(1,p*(len(chances)-index)))
        assert abs(Fraction(g['allFits'][m]['holm'])/prev-1)<1.e-8

def read_splits(name,seeds,order,flight):
    from base64 import b64decode
    from struct import iter_unpack
    steps=[]
    for seed in seeds:
        marker=read(f'races/{name}-{seed}.json')
        primary=[x for x in marker['control'] if (x['speed'],x['gap'])==(2.,16)]
        eq([x['base'] for x in primary],[v[0] for v in order[::128]])
        for block in primary:
            chunk=list(iter_unpack('<8H',b64decode(block['passTicks'],validate=True)))
            eq(len(chunk),128)
            for q in chunk:
                n,code,time,_=flight[len(steps)]
                eq(sum(t>0 for t in q),n)
                if any(not 0<t<=round(time*200) for t in q[:n]):raise ValueError(name)
                if any(b<=a for a,b in zip(q[:n],q[1:n])):raise ValueError(name)
                if code==1:eq(q[-1],round(time*200))
                steps.append(q[1::2])
    eq(len(steps),len(flight))
    return steps

def verify_splits(g,primary,main):
    eq(set(g),set(primary)-{main})
    for other,entry in g.items():
        pairs=[(a,b) for a,b in zip(primary[main],primary[other],strict=True) if a[-1] and b[-1]]
        eq(len(pairs),entry['both'])
        eq([p['through'] for p in entry['parts']],[2,4,6,8])
        for j,p in enumerate(entry['parts']):
            ticks=sum(a[j]-b[j]-(a[j-1]-b[j-1] if j else 0) for a,b in pairs)
            eq(p['seconds'],ticks/(200*len(pairs)) if pairs else None)

def check(full=False):
    manifest=read('confirmation.json')
    results=read('results.json')
    eq(results['digest'],digest(HERE/'confirmation.json'))
    if full:
        for name,h in manifest['sha256'].items():
            eq(digest(ROOT/name),h,name)
    seeds=results['seeds']
    eq(seeds,list(range(62,67)))
    with (HERE/'layouts.csv').open(newline='') as f:
        order=[(int(r['course']),int(r['start'])) for r in csv.DictReader(f)]
    eq(len(order),2048)
    eq(len({k for k,_ in order}),2048)
    panels={(x['speed'],int(x['gap']*10)):x for x in results['panels']}
    eq(set(panels),{(2.,16),(2.,0),(2.,10),(2.,20),(1.,16),(1.5,16)})
    bench={key:{} for key in panels}
    attempts=0
    clocks={}
    for m,steps in manifest['policies'].items():
        allrows=ingest(m,steps,seeds,order)
        for key,rows in zip(steps,allrows,strict=True):
            p=tuple(key)
            bench[p][m]=rows
            audit_margins(rows,panels[p]['scores'][m],len(order))
            attempts+=len(rows)
        clocks[m]=read_splits(m,seeds,order,bench[2.,16][m])
        total=results['totals'][m]
        eq(total['n'],sum(map(len,allrows)))
        eq(total['finish'],sum(x[1]==1 for table in allrows for x in table))
        eq(total['gates'],sum(x[0] for table in allrows for x in table))
    eq(attempts,results['attempts'])
    comparisons=0
    for key,p in panels.items():
        eq(set(bench[key]),set(p['scores']))
        for a,vs in manifest['pairs'].items():
            if a not in bench[key]:continue
            want=set(vs)&set(bench[key])
            eq(set(p['paired'][a]),want)
            for b in want:
                audit_delta(bench[key][a],bench[key][b],p['paired'][a][b])
                comparisons+=1
    verify_splits(results['sectors'],clocks,manifest['main'])
    audit_deadlines(results['deadlines'],bench[2.,16],manifest['main'],len(order))
    print('Verified',attempts,'rows and',comparisons,'paired comparisons on',len(order),'layouts.')
if __name__=='__main__':check('--full' in sys.argv[1:])
