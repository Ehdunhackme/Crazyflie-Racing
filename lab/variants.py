"""Controller identities resolved only from the pre-race selection record."""
from pathlib import Path
import json

# A selected transfer and an individually tuned baseline may coincide.
# Do not spend another simulation on the same policy, and do not count it twice.
STUDENTS=('imitate','imitateppo','imitatemotion')
MAPPING={'rankppo':('tunedppo','awareppo'),'rankmotion':('tunedmotion','awaremotion')}
def resolution():
    src=Path('chosen.json')
    if not src.exists():return {},()
    log=json.loads(src.read_text())
    opts=log['independent']
    assert log['name']=='tabrapid' and log['settings']['mix']==0.
    local={};extra=[]
    for code,(actor,common) in MAPPING.items():
        if opts[actor]['settings']==log['settings']:
            local[actor]=common
        else:
            local[actor]=code
            extra.append(code)
    return local,tuple(extra)

RANKED,ADDITIONAL=resolution()
def best_learned():
    arms=json.loads(Path('chosen.json').read_text())
    candidates=json.loads(Path('candidates.json').read_text())
    name=next(n for n in arms['order'] if candidates[n]['mix']==1.)
    assert name=='race'
    return candidates[name]
