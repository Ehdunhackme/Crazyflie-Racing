"""Read-only paired race report. Refuse to compare incomplete files."""
from report import *
import argparse

def fmt(ci,scale=1.,places=3):
    if ci is None:return 'n/a'
    return '['+', '.join(f'{x*scale:.{places}f}' for x in ci)+']'

def main(methods,ref,every):
    a=load(ref)
    resample=Paired()
    benchmarks={name:load(name) for name in methods}
    for key in (list(a) if every else [(2.,16),(2.,20)]):
        if key not in a:continue
        data=a[key];r=data.stats()
        print('Gate speed',key[0],'gap',key[1]/10,'reference',ref,flush=True)
        print('Layouts where at least one fit failed:',r['courses']['anyFailure'],'of',r['courses']['n'],
              'one-sided upper limit',round(100*r['courses']['upper95'],3),'%')
        print('method | gates | completed | mean_s | T90_s | paired gate difference | finish gains/losses | time difference on common finishes (s)')
        print(ref,round(r['gates'],5),str(r['finished'])+'/'+str(r['n']),round(r['seconds'],4),r['t90'],r['perSeed'])
        for name,all_data in benchmarks.items():
            if key not in all_data:continue
            z=all_data[key];other=z.stats();d=resample.compare(data,z)
            delta=d['delta']
            print(name,round(other['gates'],5),str(other['finished'])+'/'+str(other['n']),
                round(other['seconds'],4) if other['seconds'] is not None else '-',other['t90'],
                round(d['gateDiff'],4),fmt(d['gateCI'],places=4),
                str(d['won'])+'/'+str(d['lost']),
                round(delta,4) if delta is not None else '-',fmt(d['timeCI'],places=4))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('methods',choices=MODES,nargs='+')
    p.add_argument('--ref',choices=tuple(k for k in MODES if k not in SINGLE),default='refined')
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    main(args.methods,args.ref,args.all)
