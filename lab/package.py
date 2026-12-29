"""Collect model weights, code and row-level results. No machine environments or raw logs."""
from pathlib import Path
import hashlib,sys,tarfile,zipfile,os,io,json
from course import SEEDS

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def bucket(directory,alias):
    p=Path(alias)
    return p if p.is_dir() else Path(directory)

def prior():
    for directory,alias in [('../diff-fast','small'),('../diff-scale','legacy'),('../coupled','previous')]:
        path=bucket(directory,alias)
        names='gate.pt pilot.py fleet.py quad.xml replay.py world.py camera-best.pt'.split()
        if alias=='previous':
            names+=' planned.py refine.py mpc.py planner-val.csv flight-51/actor.pt physics_check.py'.split()
        for f in names:yield path/f,alias+'/'+f
        for i in SEEDS:
            for f in ('actor.pt','train.csv'):
                item=f'flight-{i}/{f}'
                yield path/item,alias+'/'+item

def sources():
    for f in ('benchmark.py previous.py racer.py pilot.py world.py camera-best.pt quad.xml fleet.py replay.py mpc.py '
            'mpc-validation.csv feedback.py refine.py course.py confidence.csv governor.py calibrate.py '
            'confidence.py search.py check_fit.py pilot_mix.py race.cpp camera.h rigid.cpp build.py '
            'check_platform.py test_camera.py test_physics.py report.py fit.py').split():yield Path(f),f
    for i in SEEDS:
        for width in [320,96]:
            f=f'gate-{width}-{i+100}.pt'
            yield Path(f),f
        for mode in ('flight','motion','critic','ppo','width/flight'):
            for name in ['actor.pt','train.csv']:
                f=f'{mode}-{i}/{name}'
                yield Path(f),f
    yield from prior()

def capture():
    # A minimal, whitelisted evaluation bundle. Omit active searches.
    with tarfile.open('eval-source.tgz','w:gz',compresslevel=3) as stream:
        for p,name in sources():
            assert p.is_file(),p
            stream.add(p,name,recursive=False)
    print(hashlib.sha256(Path('eval-source.tgz').read_bytes()).hexdigest())

def supplement():
    source=bucket('..','bootstrap')
    for name in ('camera-best.json camera-best.pt camera-progress.csv learn.py previous.pt teacher.pt '
                'race.cpp quad.xml camera.h build.py').split():
        yield source/name,'bootstrap/'+name
    base=bucket('../base','bootstrap/instrumented')
    for name in ('best.json build.py learn.py liftlab.json progress.csv quad.xml race.cpp').split():
        yield base/name,'bootstrap/instrumented/'+name
    diagnostic=Path('previous/physics-actor.pt')
    yield diagnostic if diagnostic.is_file() else Path('../intercept/flight-62/actor.pt'),diagnostic.as_posix()
    for f in ('README.md RESEARCH.md PROTOCOL.md requirements.txt remote-lock.txt train_gpu.py gather.py ablate_range.py '
          'range_check.py horizon.py harmonic.py flight_error.py ppo.py dreamer.py repeat.py figures.py race_one.py race_kit.py FLY.md save_cases.py masks.py '
          'render.py forecast.js movie.js paired_movie.js viewer.js diagnostics.py race_twin.py verify_twin.py playground.py test_playground.py playground_bundle.py PLAYGROUND.md playground/joints.csv playground/race-twin.zip playground/replay.json summarize.py test_caution.py test_limits.py '
          'hazards.py package.py rigid-before.cpp observations.csv '
          'rebuild_results.py review_misses.py miss-review.json scorecard.py log_runtime.py count_weights.py actor_test.py audit_races.py rare_events.py planning_cost.py race-results.csv choose.py candidates.json latency.py latency.csv latency-local.csv arrival.py confidence_model.py fit_envelope.py trial.py inspect_turns.py turn_report.py test_progress.py test_envelope.py test_reserve.py screen_report.py checks_extra.py '
          'apprentice.py student_scores.py test_apprentice.py latency-student.csv latency-student-local.csv '
          'reserve.py dev_reserve.py select_backup.py backup.json backup-dev.csv blackout.py blackout.json inspect_prefix.py arc_build.py arcs.py excursions.json verification.py verification.json reliability.py score_confidence.py coverage.csv reliability.json '
          'revision.md chosen.json earlier_results.py development.py dev-main.csv dev-gap.csv '
          'earlier/frozen.json earlier/PROTOCOL.md earlier/selection.md earlier/results.json '
          'historical-small.csv historical-large.csv repeat.csv cases.json held.json waiting.json wait_cases.py comparison.py panels.json horizon.csv '
          'range-test.csv range.json audit.json examples.json results.json launch-diagnostic.csv '
          'physics-after.csv physics-before.csv physics-nominal.csv linux.npz local.npz '
          'freeze.py frozen.json validate.py reproduce.py compare.py variants.py smoke_controller.py selection.md run-record.json spacing.py test_spacing.py miss_trace.py approach_trace.py residual-cases.csv recovery.csv').split():
        yield Path(f),f
    for pattern in ('distilled/*/actor.pt','distilled/*/train.csv','distilled/*/complete.json',
            'scores/*.csv','compute/*.timing','compute/*.ok','precut/*.csv','verification/*.csv','excursions/*.csv','blackout/*.csv','envelope-16[2-6].pt','envelope-16[2-6].csv',
            'sensitivity/*.csv','turns/*.csv','earlier/scores/*.csv','earlier/*.py','earlier/repeat.csv','earlier/*.npz','assets/*','flight-6[2-6]/*.csv','flight-6[2-6]/*.npy',
            'motion-6[2-6]/*.csv','motion-6[2-6]/*.npy','ppo-6[2-6]/*.csv','ppo-6[2-6]/*.npy',
            'gate-*.csv','without-range/gate-*.pt','without-range/gate-*.csv',
            'dreamer-6[2-6]/*.csv','dreamer-6[2-6]/policy.npz',
            'preview/*.csv','preview/controlled/*.csv','preview/safety/*.csv','flight-61/actor.pt','flight-61/train.csv',
            'weighted-*/flight-6*/train.csv','weighted-*/flight-6*/actor.pt','weighted-*/flight-6*/screen.csv'):
        for p in sorted(Path().glob(pattern)):
            if p.is_file():yield p,p.as_posix()

def bundle():
    files={}
    for group in (sources(),supplement()):
        for p,name in group:
            assert p.is_file() and not p.is_symlink(),p
            assert '..' not in Path(name).parts and not Path(name).is_absolute()
            if name in files:assert p==files[name]
            files[name]=p
    digest=hashlib.sha256
    def is_weight(k):return k.endswith(('.pt','/policy.npz'))
    for stem,checksum,models in [('experiments','SHA256SUMS',False),('policies','WEIGHT-SHA256SUMS',True)]:
        sums=[]
        temp=Path(stem+'.tmp')
        target=Path(stem+'.zip')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,p in sorted(files.items()):
                if is_weight(name)!=models:continue
                with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
                sums.append(h+'  '+name+'\n')
                z.write(p,name)
            z.writestr(checksum,''.join(sums))
        with zipfile.ZipFile(temp) as z:
            assert z.testzip() is None
            assert len(z.namelist())==len(sums)+1
            for line in z.read(checksum).decode().splitlines():
                h,name=line.split('  ',1)
                with z.open(name) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,name
        temp.replace(target)
        print(target.name,len(sums),'files',target.stat().st_size,'bytes')
    if Path('observations.pt').exists():
        with zipfile.ZipFile('training-tracks.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            paths=['observations.pt','observations.csv']
            sums=[]
            for f in paths:
                z.write(f)
                sums.append(digest(Path(f).read_bytes()).hexdigest()+'  '+f+'\n')
            z.writestr('TRACK-SHA256SUMS',''.join(sums))
        with zipfile.ZipFile('training-tracks.tmp') as z:assert z.testzip() is None
        Path('training-tracks.tmp').replace('training-tracks.zip')
        print('Training data',Path('training-tracks.zip').stat().st_size,'bytes')
if __name__=='__main__':
    if '--source' in sys.argv:capture()
    else:bundle()
