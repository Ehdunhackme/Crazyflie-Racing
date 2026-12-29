"""Recount all outcomes without Numpy, model weights, or a simulator.

Reuse the stdlib audit functions on the new raw data. Give that module a
private context with its own data directory. Never patch a running scorer.
"""
from pathlib import Path
import csv,sys
import importlib.util
from .influence import measure

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def functions():
    src=ROOT/'bounded'/'audit.py'
    spec=importlib.util.spec_from_file_location('_race_recount',src)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HERE=HERE
    return mod

def check_outages(info,main,bench,order):
    audit=functions()
    eq=audit.eq
    eq(info['policy'],main)
    cells={(r['peak'],round(r['gap']*10)):r for r in info['conditions']}
    eq(set(cells),set(bench))
    for key,m in cells.items():
        f=[(j%len(order),k,r,round(t*200)) for j,(k,r,t,x) in enumerate(bench[key][main]) if r!=1]
        eq(len(f),m['lost'])
        eq(len({j for j,*_ in f}),m['layouts'])
        eq(sum(r==2 for j,k,r,t in f),m['state'])
        eq(sum(r==4 for j,k,r,t in f),m['timeout'])
        for b in range(1,9):
            eq(sum(r==3 and b==k+1 for j,k,r,t in f),m['byGate'][str(b)])
        cats=['before','during','after'] if key[1] else ['noForcedGap']
        tally=dict.fromkeys(cats,0)
        for j,k,r,t in f:
            dt=t-20*order[j][1]
            label=cats[int(dt>0)+int(dt>20*key[1])] if key[1] else cats[0]
            tally[label]+=1
        eq(tally,m['when'])
    diffs=info['comparisons']
    eq([(x['long'],x['short']) for x in diffs],[(1,0),(1.6,0),(2,0),(2,1.6)])
    for x in diffs:
        audit.audit_delta(bench[2.,round(x['long']*10)][main],bench[2.,round(x['short']*10)][main],x)

def check(full=False):
    audit=functions()
    eq=audit.eq
    test=audit.read('test.json')
    results=audit.read('results.json')
    eq(results['digest'],audit.digest(HERE/'test.json'))
    eq(results['aliases'],test['aliases'])
    eq(results['main'],test['main'])
    if full:
        for path,digest in test['sha256'].items():eq(audit.digest(ROOT/path),digest,path)
    seeds=results['seeds']
    eq(seeds,list(range(62,67)))
    with (HERE/'layouts.csv').open(newline='') as f:
        order=[(int(r['course']),int(r['start'])) for r in csv.DictReader(f)]
    eq(len(order),2048)
    eq(len({k for k,_ in order}),2048)
    eq([k for k,t in order],[354004107+2000000*b+7211*i for b in range(16) for i in range(128)])
    panels={(x['speed'],round(10*x['gap'])):x for x in results['panels']}
    eq(len(panels),len(results['panels']))
    eq(set(panels),{(2.,16),(2.,0),(2.,10),(2.,20),(1.,16),(1.5,16)})
    bench={key:{} for key in panels}
    clocks={}
    n=0
    for role,plan in test['plans'].items():
        steps=plan['cells']
        tables=audit.ingest(role,steps,seeds,order)
        for row,data in zip(steps,tables,strict=True):
            key=tuple(row)
            bench[key][role]=data
            audit.audit_margins(data,panels[key]['scores'][role],len(order))
            n+=len(data)
        for s in seeds:
            info=audit.read(f'races/{role}-{s}.json')
            eq(info['simulator'],test['simulator'])
            eq(info['backend'],'jax-cpu-f32' if role=='dreamer' else 'torch-cpu-f32')
            eq(info['machine'],test['machine'])
            if role=='dreamer':
                pin=audit.read('backend.json')
                eq(test['revision'],pin['commit'])
                eq(info['jax'],{k:pin['deps'][k] for k in ('jax','jaxlib','ninjax','elements','optax')})
            else:eq(info['jax'],None)
        clocks[role]=audit.read_splits(role,seeds,order,bench[2.,16][role])
        t=results['totals'][role]
        eq(t['n'],sum(map(len,tables)))
        eq(t['finish'],sum(r[1]==1 for tb in tables for r in tb))
        eq(t['gates'],sum(r[0] for tb in tables for r in tb))
    eq(n,results['attempts'])
    eq(n,test['starts'])
    compared=0
    for key,p in panels.items():
        eq(set(bench[key]),set(p['scores']))
        def rank(a):
            data=bench[key][a]
            ts=[round(200*x[2]) for x in data if x[1]==1]
            return (-sum(x[0] for x in data),-len(ts),sum(ts),a)
        eq(sorted(bench[key],key=rank),p['order'])
        eq(measure(bench[key],seeds,order,test['main'],key==(2.,16)),p['influence'])
        required={(a,b) for a,b in test['pairs'] if a in bench[key] and b in bench[key]}
        eq(required,{(a,b) for a,d in p['paired'].items() for b in d})
        for a,b in required:
            audit.audit_delta(bench[key][a],bench[key][b],p['paired'][a][b])
            compared+=1
    check_outages(results['outages'],test['main'],bench,order)
    audit.verify_splits(results['sectors'],clocks,test['main'])
    audit.audit_deadlines(results['deadlines'],bench[2.,16],test['main'],len(order))
    print('Verified',n,'rows,',compared,'paired comparisons,',len(order),'layouts.')
if __name__=='__main__':check('--full' in sys.argv[1:])
