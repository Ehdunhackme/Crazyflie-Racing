"""Choose one fixed configuration per actor. Preserve unchanged selections too."""
import csv,json,sys,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from bounded.development import score,COLS
from bounded.configure import imports
from bounded.ranking import choose
from crossgate.platforms import inputs
from refit.validation import summary as prior_summary
from refit.locks import DIR as PRIOR
from fleet import Fleet
from feedback import hits
from tempo.layout import SELECT,PRIMARY,check
from .controller import Option,pilot,FIELDS
from .lock import DIR,h,freeze,verify,SEEDS,FAMILIES

TRIALS=tuple(zip(SELECT,(PRIMARY,)*5+((2.,20),(1.,16),(1.5,16),(2.,10),(2.,0)),strict=True))
TRIALS=tuple((b,v,q) for b,(v,q) in TRIALS)
OPTIONS={'pace':(False,False),'room':(True,False),'turn':(False,True),'both':(True,True)}
MODELS={m:(*OPTIONS,'incumbent') for m in FAMILIES}
COLUMNS=['mode','candidate','seed','base','speed','gap',*COLS,'offered','used','braked',*FIELDS[:-1],'wall']
CHUNKS=DIR/'chunks'
TABLE=DIR/'validation.csv'
OUT=DIR/'choices.json'

def earlier():
    return {m:x['chosen'] for m,x in json.loads((PRIOR/'choices.json').read_text())['board'].items()}

def option(m,label):
    if label=='incumbent':return Option(m,source=earlier()[m],forward='off')
    room,turn=OPTIONS[label]
    return Option(m,room=room,turn=turn)

def groups():
    return [(m,a,s) for m,names in MODELS.items() for a in names for s in SEEDS]

def summary(table):
    data=choose(table,MODELS,TRIALS)
    data['active']={}
    for m,rows in data['board'].items():
        selected=next(r['candidate'] for r in rows['ranking'] if r['candidate']!='incumbent')
        rows.update(nominee=selected,preferIncumbent=rows['chosen']=='incumbent')
        data['active'][m]=asdict(option(m,selected))
    return data

def lock():
    from .confirm_fit import main
    check()
    assert not CHUNKS.exists() and not TABLE.exists() and not OUT.exists()
    train=verify("training")
    sim=Fleet()
    assert train['machine']==inputs(sim)
    assert prior_summary(PRIOR/'validation.csv')==json.loads((PRIOR/'choices.json').read_text())
    main()
    files={*train['sha256'],'pulse/training.json','pulse/fits.csv','pulse/RESERVE.md','pulse/RACING.md',
           'pulse/checks.json','pulse/validation.py','pulse/test_reserve.py','pulse/test_flight.py'}
    files.update(imports(['pulse/validation.py','pulse/controller.py','pulse/test_flight.py','pulse/test_reserve.py',
                           'pulse/decision_trace.py','pulse/decisions.py','pulse/value.py','pulse/test_value.py',
                           'pulse/visibility.py','pulse/test_visibility.py','pulse/audit_actions.py']))
    files.update(('pulse/DECISIONS.md','pulse/VISIBILITY.md'))
    files.update((DIR/'example'/file).as_posix() for file in ('case.json','stay.json','change.json'))
    for folder in (DIR/'trained',Path('steering')):
        files.update(p.as_posix() for p in folder.rglob('*') if p.is_file()
                   and p.suffix in ('.py','.md','.pt','.json','.csv'))
    freeze('search',files,candidates=OPTIONS,incumbents=earlier(),actors=FAMILIES,seeds=SEEDS,
           trials=TRIALS,simulator=train['simulator'],machine=train['machine'])

def validate(r):
    count,decisions,ok=int(r['n']),int(r['decisions']),int(r['finish'])
    assert 0<=ok<=count==128 and 0<=int(r['used'])<=int(r['offered'])<=decisions
    assert 0<=int(r['braked'])<=decisions and int(r['steered'])<=int(r['steerCheck'])<=decisions
    assert int(r['throttle'])+int(r['slow'])<=int(r['eligible'])<=decisions
    assert 0<=int(r['blocked'])<=int(r['throttle'])
    if r['candidate']=='incumbent':assert all(int(r[k])==0 for k in FIELDS[:-1])

def path(j):
    return CHUNKS/f'{j:03}.csv'

def run(indices):
    torch.set_num_threads(1)
    doc=verify('search')
    sim=Fleet()
    assert inputs(sim)==doc['machine']
    assert not TABLE.exists() and not OUT.exists()
    CHUNKS.mkdir(exist_ok=True)
    for j in indices:
        assert 0<=j<len(groups())
        file=path(j)
        if file.exists():continue
        m,a,s=groups()[j]
        start=time.perf_counter()
        call=pilot(option(m,a),s)
        temp=file.with_suffix('.working')
        with temp.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(COLUMNS)
            for b,v,q in TRIALS:
                r=call(sim,b,v,q)
                assert np.array_equal(r,sim.meta) and np.isfinite(r).all() and (r[:,1]>0).all()
                scored=score(r,hits(sim))
                assert call.pace['decisions']==scored[COLS.index('decisions')]
                row=[m,a,s,b,v,q,*scored,*call.info,*(call.pace[k] for k in FIELDS[:-1]),time.perf_counter()-start]
                validate(dict(zip(COLUMNS,row,strict=True)))
                w.writerow(row)
                f.flush()
        temp.rename(file)
        print(j,m,a,s,round(time.perf_counter()-start,3),flush=True)
    verify('search')

def compile_scores():
    verify('search')
    assert not TABLE.exists() and not OUT.exists()
    source=[]
    cumulative=0.
    for j,(m,a,s) in enumerate(groups()):
        with path(j).open(newline='') as f:
            it=csv.DictReader(f)
            assert it.fieldnames==COLUMNS
            for i,(r,(b,v,q)) in enumerate(zip(it,TRIALS,strict=True)):
                validate(r)
                assert (r['mode'],r['candidate'],int(r['seed']),int(r['base']),float(r['speed']),int(r['gap']))==(m,a,s,b,v,q)
                t=cumulative+float(r['wall'])
                if source:assert t>source[-1]['wall']
                r['wall']=t
                source.append(r)
        cumulative=source[-1]['wall']
    with TABLE.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(source)
    report=summary(TABLE)
    assert report['n']==96000
    with OUT.open('x') as f:json.dump(report,f,indent=1,allow_nan=False)
    for m,board in report['board'].items():print(m,board['nominee'],board['chosen'])

def selected():
    verify('search')
    r=summary(TABLE)
    assert json.loads(OUT.read_text())==r
    return {m:Option(**x) for m,x in r['active'].items()}

if __name__=='__main__':
    torch.set_num_threads(1)
    args=sys.argv[1:]
    if args==['--lock']:lock()
    elif args==['--collect']:compile_scores()
    elif args:run([int(j) for j in args])
    else:raise SystemExit('Provide --lock, one or more job numbers, or --collect')
