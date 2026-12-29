"""Descriptive error accounting after the paired-command diagnostic.

The overall squared error, sign threshold and survival counts were fixed
before the 512 layouts. This extra decomposition came from inspecting the
cost error of the example in the figure. It is not a fresh hypothesis test.
"""
from collections import Counter
import csv,json,math
from pathlib import Path
from .lock import sha

def decomposition():
    folder=Path('branches')
    info=json.loads((folder/'signals.json').read_text())
    counts=Counter()
    for seed in range(62,67):
        path=folder/'held'/f'joint-{seed}.csv'
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['digest']
        with path.open(newline='') as f:
            for r in csv.DictReader(f):
                x,a,e=map(float,[r['cost'],r['axial'],r['estimate']])
                changed=bool(float(r['failure_difference']))
                key='flip' if changed else 'other'
                counts[key]+=1
                counts[key+'Learned']+=(x-e)**2
                counts[key+'Forward']+=(x-a)**2
                counts['outside']+=max(abs(x),abs(a),abs(e))>.4
    total=info['total']
    assert counts['flip']==info['survival']['pairs']
    assert counts['flip']+counts['other']==total['n']
    for kind,k in [('Learned','est'),('Forward','axial')]:
        assert math.isclose(counts['flip'+kind]+counts['other'+kind],total[k],rel_tol=2.e-10)
    return dict(counts,share=counts['flipLearned']/total['est'],
        remaining=1.-counts['otherLearned']/counts['otherForward'])

if __name__=='__main__':print(json.dumps(decomposition(),indent=1))
