"""Audit the new panels straight from the per-start files."""
from pathlib import Path
import csv, json, math
import numpy as np
from course import CALIBRATION_BASES, SEEDS
from verification import CONTROLLERS, data, N
from screen_report import collect,summarize
from report import read

def check_calibration(artifact):
    from score_confidence import analyze
    assert len(artifact)==12
    raw=np.loadtxt('coverage.csv',delimiter=',',skiprows=1)
    assert len(set(raw[:,0]))==len(SEEDS)
    allowed={b+7211*i for b in CALIBRATION_BASES for i in range(128)}
    assert set(raw[:,1])<=allowed
    assert (raw[:,3]<=1+raw[:,4]).all() and (raw[:,4]<=20).all()
    assert (raw[:,3]>=1).all() and set(raw[:,5])=={16,20}
    assert (raw[:,6:]>=0).all()
    # This checks both the raw estimates and all seed/layout intervals.
    for reference,row in zip(artifact,analyze(),strict=True):
        for k,v in row.items():
            if isinstance(v,dict):
                for q,x in v.items():assert np.allclose(reference[k][q],x,rtol=1e-8,atol=1e-9)
            elif isinstance(v,str):assert reference[k]==v
            else:assert np.allclose(reference[k],v,rtol=1e-8,atol=1e-9)
    print('matched prefix calibration counts and intervals verified')

def check_extra(rows):
    assert [row['gap'] for row in rows]==[1.6,2.]
    ref=data('refined')
    for method in CONTROLLERS:
        readout=data(method)
        for row in rows:
            v=round(row['gap']*10)
            x,y=ref[v],readout[v]
            val=row['stats'][method]
            from rare_events import by_course
            assert val['n']==N*len(SEEDS)
            stats=by_course(y[:,:,1])
            assert val['courses']['failureCounts']==stats['failureCounts']
            assert abs(val['courses']['upper95']-stats['upper95'])<1.e-8
            assert val['total']==int(y[:,:,0].sum())
            assert val['finished']==int(y[:,:,1].sum())
            assert val['perSeed']==y[:,:,1].sum(1).tolist()
            assert np.isclose(val['forward'],np.mean((y[:,:,3]/y[:,:,2])[y[:,:,1]>0]))
            assert val['missed']+val['bounds']+val['timeout']==N*len(SEEDS)-val['finished']
            assert abs(y[:,:,0].mean()-val['gates'])<1e-10
            times=np.sort(y[:,:,2][y[:,:,1]>0])
            assert abs(times.mean()-val['mean'])<1e-10
            need=math.ceil(.9*val['n'])
            assert val['t90']==(times[need-1] if len(times)>=need else None)
            if method=='refined':continue
            paired=(x[:,:,1]>0)&(y[:,:,1]>0)
            assert int(paired.sum())==val['pairs']
            assert abs((x[:,:,2]-y[:,:,2])[paired].mean()-val['dt'])<1.e-8
            for field in ['gateCI','timeCI','finishCI']:
                lo,hi=val[field]
                assert lo<=hi and np.isfinite([lo,hi]).all()
    print(len(rows)*N*len(SEEDS)*len(CONTROLLERS),'additional attempts verified')

def check_all():
    audit=json.loads(Path('audit.json').read_text())
    out=audit['revision']
    import actor_test,student_scores,flight_error
    for slot,values in enumerate(out['precut'],1):
        assert values['slot']==slot
        assert sum(values['count'].values())==2560
        raw=[q for s in SEEDS for q in read(f'precut/forecast-{s}.csv')
             if int(q['slot'])==slot and q['status']=='seen']
        assert len(raw)==values['count']['seen']
        for key in flight_error.METHODS:
            for tick in flight_error.HORIZONS:
                errors=[float(q[f'{key}_{tick}']) for q in raw]
                assert abs(np.mean(errors)-values['mean'][key][tick])<1.e-9
                assert abs(np.percentile(errors,90)-values['p90'][key][tick])<1.e-9
        for tick,target in values['reduction'].items():
            for key,m in target.items():
                diff=values['mean'][key][int(tick)]-values['mean']['gru320'][int(tick)]
                assert abs(m['delta']-diff)<1.e-9
                assert m['interval'][0]<=m['interval'][1]
    actor_test.verify(out['actorTest'],audit['conditions'][-1]['scores'])
    assert out['students']['training']==student_scores.training()
    import blackout,select_backup
    assert out['backup']==select_backup.rank()==json.loads(Path('backup.json').read_text())
    stress=out['blackout']
    assert stress==json.loads(Path('blackout.json').read_text())
    assert stress['names']==list(blackout.MODELS)
    for k in stress['names']:
        tests=blackout.validate(k)
        for z,probe in zip(blackout.STEPS,stress['rows'],strict=True):
            assert probe['gap']==z/10
            group=tests[z]
            d=blackout.detail(group)
            assert d==probe['scores'][k]['view']
            assert d['passed']+d['sighted_failed']+d['no_sight_failed']==d['during']
            assert 0<=d['survived']<=d['no_sight_start']<=d['no_sight']
            assert int(group.ok.sum())==probe['scores'][k]['finished']
            assert all(0<=v<=8 for v in probe['scores'][k]['gateMeans'])
    import planning_cost
    budget=planning_cost.make()
    assert out['planner']['validation']==budget['validation']
    for field in ['timing','laptop','student','studentLaptop']:
        for k,x in budget[field].items():assert np.allclose(x,out['planner'][field][k],atol=1.e-8,rtol=0.)
    for actor,settings in budget['chosen'].items():
        for option,metrics in settings.items():
            expected=out['planner']['chosen'][actor][option]
            assert all(abs(v-expected[k])<1.e-8 for k,v in metrics.items())
    assert out==json.loads(Path('results.json').read_text())['revision']
    assert out['races']==sum(q['n'] for r in audit['conditions'] for q in r['scores'].values())
    assert out['choice']==json.loads(Path('chosen.json').read_text())
    assert out['verification']==json.loads(Path('verification.json').read_text())
    assert out['coverage']==json.loads(Path('reliability.json').read_text())
    assert out['previous']==[q for q in json.loads(Path('earlier/results.json').read_text()) if q['speed']==2 and q['gap'] in (1.6,2.)]
    from earlier_results import check_original
    check_original()
    check_extra(out['verification'])
    from arcs import GROUP,match,SCALES
    assert out['excursion']==json.loads(Path('excursions.json').read_text())
    for mode in GROUP:
        groups=match(mode)
        for scale,row in zip(SCALES,out['excursion']['panels'],strict=True):
            summary=groups[scale].stats()
            for field,x in summary.items():
                y=row['scores'][mode][field]
                if field=='courses':
                    assert x['failureCounts']==y['failureCounts']
                    assert abs(x['upper95']-y['upper95'])<1.e-8
                elif x is None:assert y is None
                else:assert np.allclose(x,y,rtol=1.e-8,atol=1.e-8)
    print('larger-excursion outcomes checked')
    check_calibration(out['coverage'])
    from choose import evaluate
    selection=evaluate(json.loads(Path('candidates.json').read_text()))
    recorded=out['choice']
    import choose
    for actor in choose.ACTORS[1:]:
        other=evaluate(json.loads(Path('candidates.json').read_text()),actor)
        stored=recorded['independent'][actor]
        assert (other['name'],other['order'],other['settings'])==(stored['name'],stored['order'],stored['settings'])
        for name,arm in other['arms'].items():
            for group,values in arm.items():
                assert all(np.isclose(z,stored['arms'][name][group][field],atol=1.e-9,rtol=0.)
                           for field,z in values.items())
    assert (selection['name'],selection['settings'],selection['order'])==(recorded['name'],recorded['settings'],recorded['order'])
    for k,x in selection['arms'].items():
        for group,v in x.items():
            assert all(np.isclose(z,recorded['arms'][k][group][field],rtol=0.,atol=1.e-9) for field,z in v.items())
    timing=np.loadtxt('latency.csv',delimiter=',',skiprows=1)
    assert timing.shape[1]==5 and (timing[:,3]>=timing[:,2]).all() and timing[:,4].max()<1e-3
    assert set(timing[:,0])==set(range(5))
    trials=collect()
    for key,rows in trials.items():
        for d in rows.values():
            assert int(d['n'])==int(d['finish'])+int(d['bounds'])+int(d['miss'])==128
            assert 8*int(d['finish'])<=int(d['gates'])<=8*128
    print('development rows',sum(map(len,trials.values())),'verified')

if __name__=='__main__':check_all()
