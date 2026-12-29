"""Audit selections produced by CPython 3.13 from the 3.11 JAX runtime.

The source selections and measurements are protected by the original SHA256
locks. Integer statistics, choices and ranking order must agree exactly.
CPython changed its floating point sum in 3.12. Bound only the differences in
the auxiliary clearance summary. Nothing here changes a score.
"""
from pathlib import Path
import json,math
from bounded.lock import verify
from bounded.ranking import choose
from branches import nominate as nomination

def same(first,second,where='',record=None):
    assert type(first) is type(second),where
    if isinstance(first,dict):
        assert set(first)==set(second),where
        for k,v in first.items():same(v,second[k],where+'/'+k,record)
    elif isinstance(first,list):
        for i,(u,v) in enumerate(zip(first,second,strict=True)):same(u,v,where+'/'+str(i),record)
    elif first!=second:
        assert isinstance(first,float) and where.split('/')[-1] =='p01ByBlock',(where,first,second)
        assert math.isfinite(first) and math.isfinite(second)
        assert math.isclose(first,second,rel_tol=1.e-15,abs_tol=1.e-15),(where,first,second)
        if record is not None:record.append((where,abs(first-second)))

def chosen():
    from bounded import select as first
    from branches import select as second,preview_grid as third
    before=verify('confirmation')
    verify('nomination')
    nomination.distinct()
    diffs=[]
    for name,c in [('bounded',first),('branches',second)]:
        stem=Path(name)
        table=choose(stem/'selection.csv',c.OPTIONS,c.TRIALS)
        same(table,json.loads((stem/'choices.json').read_text()),name,diffs)
    same(third.summary(third.CSV),json.loads(third.OUT.read_text()),'preview',diffs)
    a=nomination
    assert {a.DATA.as_posix(),a.RECORD.as_posix()}<=set(before['sha256'])
    saved=json.loads(a.RECORD.read_text())
    same(choose(a.DATA,a.FAMILY,a.TRIALS),saved,'nomination',diffs)
    print('Reduced fields',sorted({name.split('/')[-1] for name,_ in diffs}))
    print('All decisions and counts exact. Float reduction differences',len(diffs),'max',max([x[1] for x in diffs],default=0.))
    return {m:r['chosen'] for m,r in saved['board'].items()}

if __name__=='__main__':print(chosen())
