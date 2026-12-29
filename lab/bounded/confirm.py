"""Freeze the principal method, exact controls, grids, pairing and contrasts."""
from pathlib import Path
import json
from branches.nominate import chosen,DATA,RECORD
from branches.lineage import OPTIONS,CONTROL
from branches.preview_grid import OUT
from .split import GRID,PRIMARY
from .baselines import OTHERS
from .decide import BOUNDED
from .configure import commit
from .lock import verify

def setup():
    nominations=chosen()
    main=nominations['ours']
    selections=json.loads(OUT.read_text())['active']
    roles=[*OTHERS,*BOUNDED,'unbounded',*OPTIONS,*CONTROL,'uncapped',*selections]
    assert len(roles)==len(set(roles)) and main in roles
    roles=[main]+[k for k in roles if k!=main]
    plan={role:GRID for role in roles}
    fixed={}
    for k in ('warm','path','event','clip','motion','policy'):
        name='preview'+k
        if selections[name]==selections['previewjoint']:
            fixed[k]=name
        else:
            fixed[k]='matched'+k
            plan[fixed[k]]=(PRIMARY,)
    pairs={m:[u for u in plan if u!=m] for m in dict.fromkeys((main,'joint','boxjoint','previewjoint','previous'))}
    # Actor-specific controls. The gain from planning is a paired contrast
    # with the very same checkpoint before enabling the preview.
    for k in ('motion','policy','warm','path','event','clip'):
        pairs['preview'+k]=[k]
    pairs['motion']=['warmmotion','smallmotion','bpttactor','policy']
    pairs['policy']=['warmpolicy','smallpolicy','ppoactor']
    pairs['warm']=['small','jointactor']
    pairs['boxmotion']=['previousbptt','motion','boxppo']
    pairs['boxppo']=['previousppo','policy']
    pairs['path']=['event','clip','warm']
    pairs['event']=['clip','warm']
    pairs['clip']=['warm']
    clips=list(dict.fromkeys([main,'ppoactor','bpttactor','dreamer','mpc','reliable',
        nominations['bptt'],nominations['ppo'],'previous','joint','warm','boxjoint','previewjoint',
        'path','event','clip','motion','policy']))
    add=['bounded/nomination.json',DATA.as_posix(),RECORD.as_posix(),'bounded/telemetry.py',
         'bounded/test_confirmation.py','bounded/deadlines.py','bounded/sectors.py',*verify('nomination')['sha256']]
    return plan,pairs,main,clips,add

if __name__=='__main__':commit(*setup())
