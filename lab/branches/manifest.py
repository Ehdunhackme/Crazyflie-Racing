"""Lock the parent snapshots, training code and curriculum before formal fits."""
from pathlib import Path
from bounded.lock import freeze,verify
from .courses import check
from .warm import SEEDS
DIR=Path('branches')
WARM=('imitate','imitatemotion','imitateppo')
ARMS={'joint':('imitate','joint'),'path':('imitate','path'),'event':('imitate','event'),
      'clip':('imitate','ppo'),'motion':('imitatemotion','path'),'policy':('imitateppo','ppo')}

def close_training():
    check()
    previous=verify('fit')['sha256']
    sources=['bounded/fit.json',*previous.keys()]
    for parent in WARM:
        for seed in SEEDS:sources.append(f'distilled/{parent}-{seed}/actor.pt')
    sources.extend(f'envelope-{seed}.pt' for seed in range(162,167))
    sources.extend(DIR/x for x in ('__init__.py','build.py','fork.cpp','sim.py','manifest.py',
        'courses.py','authority.py','student.py','train_data.py','warm.py','paired.py','smooth.py',
        'objective.py','train.py','ppo.py','PROTOCOL.md','RESEARCH.md','test_fork.py','test_student.py',
        'test_limits.py','test_objective.py','test_paired.py'))
    sources.extend(('arcs.py','verification.py','branches/pilot/imitate-62/residual.pt'))
    freeze('actors',sources)
if __name__=='__main__':close_training()
