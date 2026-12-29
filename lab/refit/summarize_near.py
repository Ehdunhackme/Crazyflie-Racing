"""Summarize only the specified validation failures, with exact pairing."""
import csv,math,statistics
from collections import defaultdict
from .locks import DIR

def missed():
    groups=defaultdict(list)
    with (DIR/'approach.csv').open() as f:
        for row in csv.DictReader(f):
            groups[row['course'],row['seed'],row['profile']].append(row)
    assert groups and all(len(g)==26 for g in groups.values())
    def summarize(g):
        row=g[-1]
        def remaining(q):return float(q['time'])-.1*int(q['frame'])
        close=min(g,key=lambda z:abs(remaining(z)-.65))
        span=[z for z in g if .5<=remaining(z)<=1.1]
        dt=float(row['time'])-.1*(int(row['cut'])+int(row['gap']))
        return dict(course=int(row['course']),gap=dt,
                    error=math.hypot(float(close['dy']),float(close['dz'])),
                    **{k:max(float(z[k]) for z in span) for k in ('r0','r4','r6')})
    return [summarize(g) for g in groups.values()]

def describe(rows):
    return dict(misses=len(rows),layouts=len({r['course'] for r in rows}),
        overHalf=sum(r['error']>.5 for r in rows),
        median=statistics.median(r['error'] for r in rows),
        **{k:sum(r[k]>.30 for r in rows) for k in ('r0','r4','r6')})

if __name__=='__main__':
    rows=missed()
    print('All',describe(rows))
    print('Through 500 ms after return',describe([r for r in rows if r['gap']<.5]))
    print('Later',describe([r for r in rows if r['gap']>=.5]))
