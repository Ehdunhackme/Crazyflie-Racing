"""Trace one decision to its validation log. This file only verifies existing flights."""
import csv,hashlib,json,math
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('refit')
DIR=ROOT/'validation_trace'

def key(row):
    return row['rule'], int(row['seed']), int(row['base']), float(row['peak']), int(row['gap'])

def describe(folder=DIR):
    meta=json.loads((folder/'run.json').read_text())
    with (folder/'log.csv').open('rb') as f:
        assert meta['sha256']==hashlib.file_digest(f,'sha256').hexdigest()
    cases=defaultdict(list)
    with (folder/'log.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            tag=key(r)
            lane=int(r['lane'])
            assert int(r['course'])==tag[2]+7211*lane
            assert int(r['code'])==3 and int(r['gate'])==int(r['gates'])+1
            assert math.isclose(float(r['extra']),float(r['radius'])-.1-math.hypot(float(r['ey']),float(r['ez'])),abs_tol=2.e-7)
            assert math.isclose(float(r['time']),(int(r['cut'])+tag[-1])*.1+float(r['from_return']))
            assert math.isclose(float(r['time']),int(r['frame'])*.1+float(r['left']))
            cases[tag,lane].append(r)
    original={}
    for path in sorted((ROOT/'chunks').glob('*.csv')):
        with path.open(newline='') as f:
            for r in csv.DictReader(f):
                if r['mode']!='joint':continue
                tag=r['candidate'],int(r['seed']),int(r['base']),float(r['speed']),int(r['gap'])
                assert tag not in original
                original[tag]=int(r['miss'])
    assert len(original)==160
    want={k:v for k,v in original.items() if v}
    replayed={tuple(s['key']):int(s['batchMiss']) for s in meta['checks']}
    assert Counter(k for k,i in cases)==want==replayed
    for seq in cases.values():
        times=[int(r['frame']) for r in seq]
        assert times==list(range(times[0],times[-1]+1)) and float(seq[-1]['left'])<=.100001
    focus=[seq for ((rule,seed,base,v,g),lane),seq in cases.items() if rule=='moderate' and v==2. and g==16]
    assert len(focus)==3 and len({seq[-1]['course'] for seq in focus})==1
    assert {int(seq[-1]['gate']) for seq in focus}=={5}
    focus.sort(key=lambda seq:float(seq[-1]['from_return']))
    seq=focus[-1]
    end=seq[-1]
    restore=int(end['cut'])+int(end['gap'])
    frame={int(t['frame']):t for t in seq}
    sample=[frame[i] for i in range(restore-1,restore+3)]
    errors=[math.hypot(float(v['dy']),float(v['dz'])) for v in sample]
    assert sample[-1]==end and 0<float(end['left'])<.02
    assert all(float(v['side'])<=-.999 for v in sample[1:3])
    assert int(sample[1]['n'])==int(sample[0]['n'])+1
    assert int(sample[2]['n'])==int(sample[1]['n'])+1
    assert int(end['n'])==int(sample[2]['n'])
    hard=[s for ((rule,seed,b,v,g),lane),s in cases.items() if rule=='guarded' and v==2. and g==16]
    guarded=[s for ((rule,*_),lane),s in cases.items() if rule=='guarded']
    assert len(guarded)==3 and not hard and all(float(s[-1]['peak'])==1.5 for s in guarded)
    return dict(checked=len(cases),layouts=len({s[-1]['course'] for s in cases.values()}),
        blocks=len(replayed),elapsed=meta['elapsed'],seed=int(end['seed']),gate=int(end['gate']),
        gap=int(end['gap'])/10,course=int(end['course']),shots=[int(a['n']) for a in sample],
        errors=errors,miss=-float(end['extra']),remaining=float(end['left']),
        offset=[float(q[-1]['from_return']) for q in focus],late=len(guarded),
        lateLayouts=len({s[-1]['course'] for s in guarded}))

if __name__=='__main__':print(json.dumps(describe(),indent=1))
