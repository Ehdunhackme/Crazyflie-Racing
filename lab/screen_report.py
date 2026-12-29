"""Summarize the development sweeps without reading any held-out scores."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import csv, argparse

def collect():
    table=defaultdict(dict)
    for f in sorted(Path('sensitivity').glob('*.csv')):
        with f.open() as handle:
            for d in csv.DictReader(handle):
                key=(f.name.split('-')[0],d['controller'],d['candidate'])
                trial=int(d['seed']),int(d['base']),float(d['speed']),int(d['gap'])
                assert trial not in table[key],(key,trial)
                assert trial[1]<1400000000 or trial[1] in (1410000000,1430000000,1450000000,1470000000)
                table[key][trial]=d
    return table

def summarize(items):
    n=sum(int(r['n']) for r in items)
    gates=sum(int(r['gates']) for r in items)
    finish=sum(int(r['finish']) for r in items)
    time=sum(float(r['time']) for r in items)/max(1,finish)
    low=np.mean([float(r['clearance10']) for r in items])
    return n,8*n-gates,n-finish,time,low

def main():
    rows=collect()
    print('suite / actor / setting | starts, gates lost, failures, seconds, Q10 | gates lost, failures by duration')
    for k,table in sorted(rows.items()):
        n,lost,failed,t,lo=summarize(list(table.values()))
        totals=[]
        for gap in (16,20):
            g=[d for key,d in table.items() if key[-1]==gap]
            if g:totals.append((gap,*summarize(g)[1:3]))
        print(*k,n,lost,failed,round(t,4),round(lo,4),totals)
if __name__=='__main__':main()
