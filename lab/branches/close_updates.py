"""Verify the saved policy fits and use a distinct manifest name.

bounded/updates.json is the planner run history, frozen with 'feedback'.
The original CLI in check_fit.py tried to create the actor manifest in
that occupied path. Keep the frozen verifier unchanged and reuse trained().
"""
from pathlib import Path
import json
from bounded.lock import freeze,verify
from .check_fit import DIR,trained

def close():
    verify('warm')
    files,outline=trained()
    obj=DIR/'updates.json'
    if not obj.exists():
        with obj.open('x') as f:json.dump(outline,f,indent=1)
    assert json.loads(obj.read_text())==outline
    lock='m_updates'
    if not Path('bounded',lock+'.json').exists():
        freeze(lock,[*files,obj,DIR/'close_updates.py'])
    verify(lock)
if __name__=='__main__':close()
