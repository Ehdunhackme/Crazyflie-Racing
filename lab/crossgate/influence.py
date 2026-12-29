"""How much does a ranking depend on a single training fit or course?

All methods lose the same rows. These are deterministic sensitivity checks,
never resamples, confidence intervals or probabilities of being the best.
Use the same field in all six conditions and an extra check including the
main-condition controls. Keep exact ties rather than alphabetizing winners.
"""
from collections import Counter

FIELD=('shared','motion','policy','old','oldmotion','oldpolicy','dreamer',
       'mpc','reliable','jointactor','ppoactor','bpttactor')

def records(panel):
    """Convert score arrays to exact loss components in fit-major order."""
    return [(int(g),int(r),float(t)) for g,r,t in zip(panel.gates.flat,panel.code.flat,panel.time.flat,strict=True)]

def by_unit(flights,seeds,courses):
    assert len(flights)==len(seeds)*len(courses)
    byfit=[[0,0,0] for _ in seeds]
    bycourse=[[0,0,0] for _ in courses]
    for index,row in enumerate(flights):
        seed,course=divmod(index,len(courses))
        g,r,t=row[:3]
        ticks=round(200*t)
        assert abs(t-.005*ticks)<1.e-6 and (g==8)==(r==1)
        for group in (byfit[seed],bycourse[course]):
            group[0]-=g
            group[1]-=int(r==1)
            if r==1:group[2]+=ticks
    whole=tuple(map(sum,zip(*byfit,strict=True)))
    assert whole==tuple(map(sum,zip(*bycourse,strict=True)))
    return whole,byfit,bycourse

def lead(table):
    # A time comparison is reached only at identical finish count. One tick
    # of summed finish time separates two methods even if the means round alike.
    target=min(table.values())
    return sorted(k for k,score in table.items() if score==target)

def minus(x,y):return (x[0]-y[0],x[1]-y[1],x[2]-y[2])

def study(bench,names,seeds,courses,main):
    assert main in names and len(set(names))==len(names)
    assert len(seeds)>=2 and len(courses)>=2
    items={k:by_unit(bench[k],seeds,courses) for k in names}
    ranks={k:v[0] for k,v in items.items()}
    winners=lead(ranks)
    # Competition ranking. Exact ties share a position.
    place=1+sum(s<ranks[main] for s in ranks.values())
    gates=sorted(k for k,x in ranks.items() if x[0]==min(t[0] for t in ranks.values()))
    finishes=sorted(k for k,x in ranks.items() if x[1]==min(t[1] for t in ranks.values()))
    def omission(i,j):return lead({k:minus(ranks[k],q[i][j]) for k,q in items.items()})
    alone=[lead({k:q[1][j] for k,q in items.items()}) for j in range(len(seeds))]
    drop=[omission(1,j) for j in range(len(seeds))]
    by_layout=[omission(2,j) for j in range(len(courses))]
    counter=Counter(tuple(w) for w in by_layout)
    changed=[c for c,new in zip(courses,by_layout,strict=True) if new!=winners]
    return dict(field=list(names),rank=place,leaders=winners,gates=gates,finishes=finishes,
                fitOnly=alone,omitFit=drop,
                removals=[dict(leaders=list(k),n=n) for k,n in sorted(counter.items())],
                changed=changed,layoutLeads=sum(main in z for z in by_layout),layoutTies=sum(main in z and len(z)>1 for z in by_layout),
                fitLeads=sum(main in z for z in drop),fitTies=sum(main in z and len(z)>1 for z in drop))

def measure(bench,seeds,order,main,include_controls):
    ids=[int(k) for k,t in order]
    assert len(set(ids))==len(ids)
    out=dict(full=study(bench,FIELD,seeds,ids,main))
    if include_controls:out['all']=study(bench,sorted(bench),seeds,ids,main)
    return out
