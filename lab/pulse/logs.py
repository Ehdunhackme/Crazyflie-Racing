"""Exact paired course identities. Shared scoring with the larger comparison."""
from pathlib import Path
import csv,json
import numpy as np
from course import HEADER
from bounded.metrics import Panel
from bounded.sectors import ticks
from bounded.telemetry import aggregate
from .layouts import TEST
from .layouts import SEEDS,layouts,PRIMARY
from .lock import DIR,h

RACES=DIR/'races'
ORDER=layouts(TEST)
N=len(ORDER)
assert len(set(ORDER))==N==2048

def readfile(path,role,s,conditions):
    table={}
    with Path(path).open(newline='') as f:
        data=csv.reader(f)
        assert next(data)==HEADER
        for v,q in conditions:
            rows=np.empty((N,4))
            for i,(course,start) in enumerate(ORDER):
                name,seed,c,u,g,t,out,cleared,time,x,margin=next(data)
                assert (name,int(seed),int(c),float(u),int(g),int(t))==(role,s,course,v,q,start)
                k,r,z,pos=int(cleared),int(out),float(time),float(x)
                assert 0<=k<=8 and r in (1,2,3,4) and (k==8)==(r==1)
                assert 0.<z<=20. and abs(z*200-round(z*200))<1.e-7 and (r!=4 or z==20.)
                assert (r==3)==bool(margin) and (not margin or float(margin)<=0.)
                assert np.isfinite(pos)
                rows[i]=[k,r,z,pos]
            table[v,q]=rows
        assert next(data,None) is None and len(table)==len(conditions)
    return table

def single(role,s,conditions,digest):
    base=RACES/f'{role}-{s}'
    doc=json.loads(base.with_suffix('.json').read_text())
    csvfile=base.with_suffix('.csv')
    assert doc['mode']==role and doc['seed']==s and doc['digest']==h(csvfile)
    assert digest==doc['simulator']
    order=[(b,v,q) for v,q in conditions for b in TEST]
    meta=doc['control']
    assert [(x['base'],x['speed'],x['gap']) for x in meta]==order
    assert all(('passTicks' in row)==((v,q)==PRIMARY) for row,(_,v,q) in zip(meta,order))
    assert doc['decisions']==sum(row['decisions'] for row in meta)
    return readfile(csvfile,role,s,conditions),doc

def allseeds(role,conditions,digest):
    byseed=[single(role,s,conditions,digest) for s in SEEDS]
    out={}
    for k in conditions:
        p=Panel(np.stack([table[k] for table,_ in byseed]))
        records=[r for _,d in byseed for r in d['control'] if (r['speed'],r['gap'])==k]
        p.commands=aggregate(records,p)
        changes=sum(row.get('used',0) for row in records)
        offers=sum(row.get('offered',0) for row in records)
        assert 0<=changes<=offers<=p.commands['decisions']
        braked=sum(row.get('braked',0) for row in records)
        assert 0<=braked<=p.commands['decisions']
        p.commands.update(used=changes,offered=offers,braked=braked)
        if any('pace' in r for r in records):
            assert all('pace' in r and r['pace']['decisions']==r['decisions'] for r in records)
            for name in records[0]['pace']:
                if name=='decisions':continue
                p.commands['pace_'+name]=sum(r['pace'][name] for r in records)
        if k==PRIMARY:p.clock=ticks(records,p)
        out[k]=p
    return out,[doc for _,doc in byseed]
