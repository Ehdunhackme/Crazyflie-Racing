"""Hash the actual controller dependencies and checkpoint choices before evaluation."""
from package import sources,ROOT
from pathlib import Path
from course import SEEDS
from variants import STUDENTS
from report import MODES
import hashlib,sys,datetime,json

def entries():
    for p,name in sources():
        if name.endswith('.pt') or name in ['pilot.py','feedback.py','racer.py','world.py','course.py','governor.py',
                      'replay.py','fleet.py','benchmark.py','previous.py','refine.py','mpc.py','camera.h','race.cpp','rigid.cpp','quad.xml',
                      'mpc-validation.csv','confidence.csv'] or name.split('/')[0] in ('small','legacy','previous'):
            yield name,p
    for s in SEEDS:
        for m in ('flight','motion','ppo'):
            name=f'{m}-{s}/selected.npy'
            yield name,Path(name)
        for method in STUDENTS:
            for key in ['actor.pt','train.csv','complete.json']:
                sub=f'distilled/{method}-{s}/{key}'
                yield sub,Path(sub)
        p=f'dreamer-{s}/policy.npz'
        yield p,Path(p)
    for s in SEEDS:
        f=f'envelope-{s+100}.pt'
        yield f,Path(f)
    for name in ['spacing.py','dreamer.py','PROTOCOL.md','selection.md','confidence_model.py',
                 'fit_envelope.py','arrival.py','chosen.json','choose.py','candidates.json','revision.md','verification.py',
                 'reliability.py','arc_build.py','arcs.py','trial.py','score_confidence.py','report.py','actor_test.py','horizon.py','harmonic.py','flight_error.py','repeat.py','reproduce.py','rare_events.py','planning_cost.py','variants.py','screen_report.py','save_cases.py','comparison.py','apprentice.py','student_scores.py','test_apprentice.py','latency.py','wait_cases.py','blackout.py','reserve.py','dev_reserve.py','select_backup.py','backup.json','backup-dev.csv']:
        yield name,Path(name)
def main():
    memo=Path('frozen.json')
    d={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in entries()}
    if not memo.exists():
        assert not list(Path('scores').glob('*.csv'))
        assert not list(Path('blackout').glob('*.csv'))
        assert not list(Path('precut').glob('*.csv'))
        assert not list(Path('verification').glob('*.csv'))
        assert not Path('coverage.csv').exists()
        assert not list(Path('excursions').glob('*.csv'))
        assert not list(Path().glob('dreamer-*/scores.csv'))
        memo.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              modes=MODES,sha256=d),indent=1)+'\n')
    meta=json.loads(memo.read_text())
    assert meta['sha256']==d and meta['modes']==list(MODES)
    print(meta['utc'],len(d),'dependencies verified')
if __name__=='__main__':main()
