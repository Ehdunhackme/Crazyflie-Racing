"""Recompute all descriptive statistics and the registered primary interval."""
from collections import Counter
import csv,json,itertools,math,statistics
import numpy as np
from .layouts import SEEDS,DIAGNOSTIC
from .locks import DIR,verify

def main():
    verify('diagnostic')
    stats=json.loads((DIR/'forecasts.json').read_text(encoding='utf8'))
    rows=[]
    for seed in SEEDS:
        with (DIR/'forecast'/f'{seed}.csv').open() as stream:
            for row in csv.DictReader(stream):
                assert int(row['seed'])==seed
                rows.append(row)
    layouts=[b+7211*i for b in DIAGNOSTIC for i in range(128)]
    order=list(itertools.product(SEEDS,(2.,0.),layouts,(1,2)))
    assert len(rows)==len(order)==stats['rows']==20480
    assert order==[(int(r['seed']),float(r['speed']),int(r['course']),int(r['slot'])) for r in rows]
    seen=set()
    primary=None
    for panel in stats['panels']:
        tag=(panel['speed'],panel['slot'],panel['byCount'])
        assert tag not in seen
        seen.add(tag)
        pool=[r for r in rows if (float(r['speed']),int(r['slot']))==tag[:2]]
        assert dict(Counter(r['status'] for r in pool))==panel['statuses']
        low,high={'all':(1,999),'few':(1,5),'middle':(6,12),'many':(13,999)}[tag[2]]
        picks=[r for r in pool if r['status']=='seen' and low<=int(r['sightings'])<=high]
        assert len(picks)==panel['n']>0 and len({r['course'] for r in picks})==panel['courses']
        for cell in panel['cells']:
            suffix=f"_{cell['measure']}_{round(cell['seconds']*10)}"
            for name,m in cell['values'].items():
                col=[float(r[name+suffix]) for r in picks]
                assert abs(m['mean']-statistics.fmean(col))<1.e-12
                assert sum(z>.595 for z in col)==m['above']
                assert abs(statistics.quantiles(col,n=40,method='inclusive')[-1]-m['p975'])<1.e-12
                if name!='learned':
                    paired=cell['contrasts'][name]
                    diffs=[float(r['learned'+suffix])-x for x,r in zip(col,picks,strict=True)]
                    assert abs(statistics.fmean(diffs)-paired['mean'])<1.e-12
            if tag==(2.,2,'all') and suffix=='_xyz_20':
                assert cell==stats['primary']
                primary=pool
    present=set()
    for record in rows:
        if record['status']!='seen':continue
        pair=(float(record['speed']),int(record['slot']))
        count=int(record['sightings'])
        present.add((*pair,'all'))
        present.add((*pair,'few' if count<6 else 'middle' if count<13 else 'many'))
    assert seen==present and primary
    # A separate bootstrap implementation. Draw multiplicities match
    # the registered sample. Use a difference per observation and
    # explicitly count which observed pairs survive each resample.
    m=np.zeros((5,len(layouts)),dtype=np.float64)
    d=m.copy()
    for i,r in enumerate(primary):
        if r['status']=='seen':
            m.flat[i]=1.
            d.flat[i]=float(r['learned_xyz_20'])-float(r['shared_xyz_20'])
    rng=np.random.default_rng(413455)
    runs=rng.multinomial(5,[.2]*5,5000)
    courses=rng.multinomial(len(layouts),[1/len(layouts)]*len(layouts),5000)
    paired=[]
    for seeds,counts in zip(runs,courses,strict=True):
        n=seeds.dot(m.dot(counts))
        assert n>0
        paired.append(seeds.dot(d.dot(counts))/n)
    ci=stats['primary']['contrasts']['shared']['ci']
    np.testing.assert_allclose(np.quantile(paired,[.025,.975]),ci,rtol=0.,atol=1.e-12)
    print('Checked',len(seen),'panels,',len(rows),'slots,',int(m.sum()),'primary observations')
    print('Paired mean change',d.sum()/m.sum(),'m, 95% interval',ci)
if __name__=='__main__':main()
