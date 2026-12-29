"""Make the four choices from development only. Never read selection/test rows."""
import json
from pathlib import Path
from dataclasses import asdict,replace
from .locks import DIR
from .recovery import Variant
from .pace_screen import PROPOSALS,BASE
from .report_recovery import braking
from .screen_recovery import cases
from .layouts import DEVELOP,GRID

def profiles():
    regular=braking(DIR/'uniform')
    difficult=braking(DIR/'optional')
    assert set(regular)=={'plain',*PROPOSALS} and set(difficult)==set(PROPOSALS)
    for name,records,expected in [('uniform',regular,[[62,b,v,q] for b,(v,q) in zip(DEVELOP,GRID,strict=True)]),
                                  ('optional',difficult,[list(r) for r in cases()])]:
        log=json.loads((DIR/name/'plan.json').read_text())
        assert log['cases']==expected
        for k,r in records.items():
            p=PROPOSALS[k] if k!='plain' else replace(BASE,lag=-1)
            assert log['pilots'][k]==asdict(p)
            assert r['n']==128*len(expected)
    def rank(k):
        a,b=regular[k],difficult[k]
        return (-a['gates'],-a['finished'],-b['gates'],-b['finished'],a['seconds'],b['seconds'],k)
    best=min(('stale','smooth','guarded'),key=rank)
    menu={'plain':replace(BASE,lag=-1)}
    menu.update({k:PROPOSALS[k] for k in ('moderate','limited',best)})
    assert all(p.actor=='joint' and p.observer=='learned' and p.weight==18. for p in menu.values())
    result={k:{name:v for name,v in asdict(p).items() if name!='actor'} for k,p in menu.items()}
    assert len(set(menu.values()))==len(menu)==4
    return result

def write():
    menu=profiles()
    path=DIR/'settings.py'
    src='"""Fixed development menu. Rebuilt from shortlist.profiles()."""\nPROFILES={\n'
    for key,options in menu.items():
        src+='    '+repr(key)+':'+repr(options)+',\n'
    src+='}\n'
    if not path.exists():
        with path.open('x',encoding='utf8',newline='\n') as f:f.write(src)
    assert path.read_text(encoding='utf8')==src
    print('selected from development only:',list(menu))
if __name__=='__main__':write()
