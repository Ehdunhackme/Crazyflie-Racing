"""Fail on unpaired races, impossible scores, mismatched splits or stale artifacts."""
from report import *
import sys,hashlib

def check_files():
    for name in ['SHA256SUMS','WEIGHT-SHA256SUMS','TRACK-SHA256SUMS']:
        if not Path(name).exists():continue
        for line in Path(name).read_text().splitlines():
            digest,f=line.split('  ',1)
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
        print('checksums OK',name)

def split():
    from course import CALIBRATION_BASES,PILOT_BASES
    from verification import EXTRA
    from arcs import BASES as ARC_BASES
    main={c for c,_ in LAYOUTS}
    held=set(main)
    for base in (*CALIBRATION_BASES,*EXTRA,*ARC_BASES):
        courses={base+i*7211 for i in range(128)}
        assert held.isdisjoint(courses)
        held.update(courses)
    assert len(held)==3072
    def check(base,lanes=128):
        assert not (held & {base+i*7211 for i in range(lanes)}),base
    for f in ('observations.csv','preview/reserve.csv','preview/gradient-screen.csv'):
        for r in read(f):check(int(r['base']))
    for r in read('range-test.csv')+read('historical-small.csv')+read('historical-large.csv'):
        assert int(r['course']) not in held
    for seed in (61,*SEEDS):
        for i in range(8):check(620000000+seed*30000000%400000000+i*1500000)
    for seed in SEEDS:
        for mode in ('flight','motion','ppo'):
            for fp in ('search','selection'):
                for row in read(f'{mode}-{seed}/{fp}.csv'):check(int(row['base']))
    for b in (416000000,383000000,386000000,1322000000,1326000000,1330000000,1334000000,1338000000):check(b)
    # Planner distillation training and validation are separate.
    for seed in SEEDS:
        for i in range(12):check(1700000000+(seed-62)*26000000+i*2000000)
    for i in range(4):check(1840000000+i*2000000)
    # Include the two original PPO curricula and all extra development screens.
    for seed,steps in ((19,260),(49,120)):
        for i in range(steps+1):check(seed*100000+i)
    for base in (840838,1063000000,1065000000,1074000000,1870000000,1890000000,1140000000,1142000000,1144000000,1146000000,
                 1150000000,1152000000,1154000000,1156000000,
                 1170000000,1172000000,1174000000,1176000000,
                 2050000000,2060000000,2070000000,2080000000):
        check(base)
    for base in (*PILOT_BASES,1100000000,1102000000,1104000000,1106000000,
                 1110000000,1112000000,1114000000,1116000000):check(base)
    for path in Path('sensitivity').glob('*.csv'):
        for row in read(path):check(int(row['base']))
    for path in Path('preview/safety').glob('*.csv'):
        for row in read(path):check(int(row['base']))
    assert len(main)==512
    print('checked disjoint 512 main, 1536 verification 512 calibration and 512 amplitude courses against development')
    return main

def platform():
    ref=np.load('linux.npz')
    check=np.load('local.npz')
    assert len(ref.files)==64 and set(ref.files)==set(check.files)
    diff={s:max(float(np.max(np.abs(ref[k]-check[k]))) for k in ref.files if k.endswith('_'+s))
          for s in ('initial','targets','step10','gate10')}
    print('platform differences',diff)
    assert max(diff.values())<1.e-5

def logs():
    held=split()
    stats=training()
    assert history()[:2]==[328,403]
    print('history',history())
    total=0
    for mode in MODES:
        cond=load(mode)
        assert len(cond)==(4 if mode in SHORT else len(CONDITIONS))
        for key,data in cond.items():
            assert np.isfinite(data.time).all() and np.isfinite(data.speed).all()
            assert np.all(np.abs(np.round(data.time*200)-data.time*200)<1.e-4)
            assert np.all(data.time[data.code==4]==20)
            assert np.all((data.code==1)==(data.gates==8))
            for r in data.rows:
                margin=r['miss_margin']
                assert (r['result']=='3')==bool(margin)
                if margin:assert float(margin)<=0.
            total+=data.gates.size
    assert len(read('repeat.csv'))==768
    assert len(read('observations.csv'))==64
    assert sum(int(r['tracks']) for r in read('observations.csv'))==59868
    assert sum(int(r['validation']) for r in read('observations.csv'))==7471
    assert np.loadtxt('physics-nominal.csv',delimiter=',',skiprows=1)[-1,1]<1.e-6
    assert all(len(read(f'without-range/gate-320-{s+100}.csv'))>=32 for s in SEEDS)
    print(len(MODES),'controller variants;',total,'paired race records')
    return total

def paired_evidence(audit,results):
    # Reconstruct all numerator/denominator counts from the original rows.
    by={(row['speed'],round(10*row['gap'])):row for row in audit['conditions']}
    assert list(by)==list(CONDITIONS)
    ref=load('refined')
    for k in MODES:
        for condition,x in load(k).items():
            row=by[condition]
            r=row['scores'][k]
            actual=x.stats()
            for name,v in actual.items():
                if name=='courses':
                    from rare_events import by_course
                    test=r[name]
                    assert test['anyFailure']==sum(any(~col) for col in x.ok.T)
                    assert test['failureCounts']==v['failureCounts']
                    assert test['n']==v['n'] and test['policies']==v['policies']
                    assert abs(test['upper95']-v['upper95'])<1.e-8
                elif v is None:assert r[name] is None
                else:assert np.allclose(r[name],v,rtol=0,atol=1.e-8),(k,name,r[name],v)
            assert r['missed']+r['bounds']+r['timeout']+r['finished']==r['n']
            if k=='refined':continue
            a=ref[condition]
            d=row['paired'][k]
            assert d['won']==int((a.ok&~x.ok).sum()) and d['lost']==int((~a.ok&x.ok).sum())
            common=a.ok & x.ok
            assert d['both']==int(common.sum())
            assert abs((a.gates-x.gates).mean()-d['gateDiff'])<1e-10
            if common.any():assert abs((a.time-x.time)[common].mean()-d['delta'])<1.e-9
            else:assert d['delta'] is None
    for row in results['speeds']:
        expected=by[(row['speed'],16)]
        for key in ('scores','paired'):assert row[key]==expected[key]
    for name,speed in [('original',0.),('gaps',2.)]:
        for row in results[name]:
            expected=by[(speed,round(row['gap']*10))]
            assert all(s==expected['scores'][k] for k,s in row['scores'].items())
    print('all table cells, paired denominators and durations checked against raw rows')

def article(total):
    audit=json.loads(Path('audit.json').read_text())
    results=json.loads(Path('results.json').read_text())
    examples=json.loads(Path('examples.json').read_text())
    assert sum(s['n'] for row in audit['conditions'] for s in row['scores'].values())==total
    assert audit['history']==results['history']==history()
    assert results['speeds'][-1]['speed']==2.
    assert [r['gap'] for r in results['gaps']]==[0.,1.,1.6,2.]
    assert all(all(k in row['scores'] for k in MODES) for row in results['speeds'])
    assert np.allclose([q['rmse'] for q in examples['plots']],[q['rmse'] for q in json.loads(Path('panels.json').read_text())])
    assert examples['pred']['2.0'][-1]['n']==514
    assert examples['density']['n']==544
    # Verify the median example identity against the rows, including ties.
    races=load('refined')[(2.,16)].rows
    successes=sorted([r for r in races if r['result']=='1'],key=lambda z:(float(z['time']),z['course'],z['seed']))
    mid=successes[len(successes)//2]
    clip=examples['clip']
    assert clip['course']==int(mid['course']) and clip['policy']==int(mid['seed'])
    assert abs(clip['seconds']-float(mid['time']))<1.e-4
    # Check the deterministic miss selection and the 2 s fallback separately.
    misses=None
    for controller,gap in (('refined',16),('refined',20),('firstplan',20),('staticpos',16)):
        group=load(controller)[2.,gap]
        candidates=sorted([r for r in group.rows if r['result']=='3'],
                          key=lambda r:(-float(r['miss_margin']),r['course'],r['seed']))
        if candidates:
            misses=candidates
            break
    assert misses
    failed=misses[len(misses)//2]
    example=examples['miss']
    assert (example['controller'],example['course'],example['policy'],example['gap'])==(
        controller,int(failed['course']),int(failed['seed']),gap/10)
    assert abs(example['final']-float(failed['miss_margin']))<2e-6
    from wait_cases import check
    assert examples['wait']==check(json.loads(Path('waiting.json').read_text()))
    paired_evidence(audit,results)
    for panel in examples['plots']:
        for field in ('truth','bank','pred'):
            pts=np.asarray(panel[field])
            assert pts.shape==(2,21,3)
            # Figure 2A in crazyflie-interactive.tsx uses relative coordinates.
            # Its 175.5 x 135 viewport maps x from -6 to 8 and y from -3 to 3.5.
            assert np.isfinite(pts).all(),field
            assert (pts[:,:,0]>=-6.).all() and (pts[:,:,0]<=8.).all(),field
            assert (pts[:,:,1]>=-3.).all() and (pts[:,:,1]<=3.5).all(),field
    for values,overflow in zip(examples['density']['hist'],examples['density']['overflow']):
        n=examples['density']['trials']
        assert abs(sum(values)*examples['density']['step']*n+overflow-n)<.001
    clips=json.loads(Path('cases.json').read_text())
    held=json.loads(Path('held.json').read_text())
    i=clips[0]['start']*20+1
    assert clips[0]['motion'][:i]==held['motion'][:i]
    assert clips[0]['images'][:clips[0]['start']]==held['images'][:held['start']]
    for c in clips+[held]:
        assert c['motion'][-1][15:17]==c['rows'][-1][15:17]
        assert len(c['motion'])==round(c['motion'][-1][0]*200)+1
        assert np.isfinite(np.asarray(c['motion'])).all()
        assert np.max(np.abs(np.linalg.norm(np.array(c['motion'])[:,4:8],axis=1)-1.))<1.e-5
        assert all(q==[112*84*10] for q in c['images'][c['start']:c['start']+c['span']])
    from review_misses import check as check_misses,outcomes
    assert outcomes(check_misses(show=False))==results['revision']['limits']
    from verify_twin import verify
    from test_playground import run
    verify(clips[0],Path('playground'),False)
    run(Path('playground'))
    from checks_extra import check_all
    check_all()
    print('media, audit and article agree on layout and metrics')

if __name__=='__main__':
    if '--hash' in sys.argv:check_files()
    elif '--splits' in sys.argv:split()
    else:
        platform()
        n=logs()
        if '--logs' not in sys.argv:article(n)
