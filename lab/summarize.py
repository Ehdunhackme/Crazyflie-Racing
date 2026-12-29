"""Compute every comparison on the same (seed, layout) pairs."""
from report import *
from diagnostics import gallery, failure
import actor_test,flight_error

def verification_misses():
    from verification import SEEDS,LAYOUTS,EXTRA
    selected=[]
    for seed in SEEDS:
        logs=read(f'verification/refined-{seed}.csv')
        rows=[r for r in logs if int(r['gap'])==16]
        assert [(int(r['course']),int(r['start'])) for r in rows]==LAYOUTS
        for r in rows:
            assert float(r['speed'])==2. and int(r['seed'])==seed and r['mode']=='refined'
            if int(r['result'])==1:continue
            end=int(r['start'])+16
            selected.append(dict(course=int(r['course']),seed=seed,gate=int(r['gates'])+1,code=int(r['result']),
                       when=float(r['time']),end=end/10,after=float(r['time'])>end/10))
    return dict(count=len(selected),layouts=len({r['course'] for r in selected}),
                after=sum(r['after'] for r in selected),first=min((r['gate'] for r in selected),default=None),
                episodes=selected)

def summarize():
    # Keep the primary failure trace and numeric matrices. Keeping every CSV
    # dictionary alive alongside the trajectory diagnostics is unnecessary.
    bench={}
    for name in MODES:
        cond=load(name)
        for key,trials in cond.items():
            if (name,key)!=('refined',(2.,16)):trials.rows=None
        bench[name]=cond
    tool=Paired()
    rows=[]
    for v,ticks in CONDITIONS:
        at={model:q[v,ticks] for model,q in bench.items() if (v,ticks) in q}
        primary=at['refined']
        scores={k:z.stats() for k,z in at.items()}
        controls={k:tool.compare(primary,z) for k,z in at.items() if k!='refined'}
        if v==2. and ticks==16:
            times={k:tool.time_draws(z) for k,z in at.items() if z.ok.mean()>=.86}
            for k,t in times.items():
                both=np.isfinite(t)&np.isfinite(times['refined'])
                scores[k]['t90Finite']=int(np.isfinite(t).sum())
                lo,hi=np.sort(t)[[124,4874]]
                scores[k]['t90CI']=[float(x) if np.isfinite(x) else None for x in (lo,hi)]
                if k=='refined':continue
                controls[k]['paired90N']=int(both.sum())
                controls[k]['paired90CI']=np.percentile(times['refined']-t,[2.5,97.5]).tolist() if both.all() else None
        rows.append(dict(speed=v,gap=ticks/10,scores=scores,paired=controls))
        print(v,ticks,'finishes',scores['refined']['finished'],'mean gates',scores['refined']['gates'])
    print('Primary setting. Mean gates, completions, time, T90, paired finish delta in pp with crossed 95% CI and paired time delta in s.')
    for key,r in rows[-1]['scores'].items():
        p=rows[-1]['paired'].get(key)
        print(key.ljust(12),round(r['gates'],3),r['finished'],round(r['seconds'] or 0,3),r['t90'],
              '' if not p else (round(p['finishDiff'],2),np.round(p['finishCI'],2),round(p['delta'] or 0,3)))
    print('Total races',sum(s['n'] for row in rows for s in row['scores'].values()))
    out=dict(conditions=rows,training=training(),history=history(),failure=failure(bench['refined'][2.,16].rows))
    previous=json.loads(Path('earlier/results.json').read_text())
    assert [(row['speed'],round(row['gap']*10)) for row in previous]==list(CONDITIONS)
    import planning_cost,student_scores,review_misses
    out['revision']={
        # Descriptive follow-up prompted by the fixed-time ablation.
        # Compare the two outputs of one fitted network with all other
        # settings held fixed. No change to selection, scoring or rank.
        'targetClock':[{ 'ticks':g,
                          'fixedVsArrival':tool.compare(bench['sameclock'][2.,g],bench['learned'][2.,g]),
                          'arrivalVsTable':tool.compare(bench['learned'][2.,g],bench['refined'][2.,g])
                        } for g in (16,20)],
        'limits':review_misses.outcomes(review_misses.check(show=False)),
        'precut':flight_error.summarize(),
        'actorTest':actor_test.measure(bench,tool),
        'students':student_scores.compare(bench,tool),
        'planner':planning_cost.make(),
        'choice':json.loads(Path('chosen.json').read_text()),
        'backup':json.loads(Path('backup.json').read_text()),
        'blackout':json.loads(Path('blackout.json').read_text()),
        'verification':json.loads(Path('verification.json').read_text()),
        'later':verification_misses(),
        'excursion':json.loads(Path('excursions.json').read_text()),
        'coverage':json.loads(Path('reliability.json').read_text()),
        'previous':[q for q in previous if q['speed']==2. and q['gap'] in (1.6,2.)],
        'races':sum(s['n'] for row in rows for s in row['scores'].values()),
    }
    write('audit.json',out)
    # Only complete cases shared by every method enter the main speed table.
    # The gap sweep has its own schema because some interventions are unavailable.
    main=[dict(speed=q['speed'],scores=q['scores'],paired=q['paired']) for q in rows[-3:]]
    def duration(v):
        points=sorted((q for q in rows if q['speed']==v),key=lambda q:q['gap'])
        return [dict(gap=q['gap'],scores={k:q['scores'][k] for k in
          ('refined','flight','reliable','mpc','ppo','dreamer','motion',*STUDENTS,'tunedppo','tunedmotion','firstplan','learned','fittedhead','sameclock','noanchor','nolateral','awareppo','awaremotion',*ADDITIONAL,'norisk','noguard')}) for q in points]
    write('results.json',dict(speeds=main,gaps=duration(2.),original=duration(0.),
                            failure=out['failure'],history=out['history'],
                            training=out['training'],revision=out['revision']))
    del bench,tool
    write('examples.json',gallery())
    import scorecard
    scorecard.make()

if __name__=='__main__':summarize()
