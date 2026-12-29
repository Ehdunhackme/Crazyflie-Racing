"""Rank complete validation arms using only the two development panels."""
from pathlib import Path
from screen_report import collect, summarize
from course import SEEDS
import json

# The decision table is fixed before the comparison actors run.
# No candidate can be removed from one controller after a poor result.
FINALISTS=tuple("steady dtable middle ceiling lookup window tabwindow race tabrace edge tabedge wide tabwide rapid tabrapid".split())
ACTORS=('refined','tunedppo','tunedmotion')

def evaluate(candidates,actor='refined',require_grid=True):
    def measurements(records):
        n,lost,fail,t,clear=summarize(records)
        assert n>0
        return dict(n=n,passed=8*n-lost,finished=n-fail,seconds=t)
    table=collect()
    arms={}
    for (suite,controller,name),r in table.items():
        if suite!='select' or controller!=actor or name=='previous':continue
        extra=table.get(('expand',controller,name))
        if not extra:continue
        assert len(r)==40 and len(extra)==20 and not r.keys()&extra.keys()
        records={**r,**extra}
        assert {key[0] for key in records}==set(SEEDS)
        signatures=[{key[1:] for key in records if key[0]==s} for s in SEEDS]
        assert all(sig==signatures[0] for sig in signatures)
        arms[name]=dict(overall=measurements(list(records.values())),
            main=measurements([v for k,v in records.items() if k[3]==16]),
            long=measurements([v for k,v in records.items() if k[3]==20]))
        assert arms[name]['main']['n']==5120 and arms[name]['long']['n']==2560
    assert len(arms)>=4
    if require_grid:
        assert set(arms)==set(FINALISTS),(actor,set(FINALISTS)-set(arms),set(arms)-set(FINALISTS))
        ref=set(table['select','refined',FINALISTS[0]])|set(table['expand','refined',FINALISTS[0]])
        for candidate in FINALISTS:
            current=set(table['select',actor,candidate])|set(table['expand',actor,candidate])
            assert current==ref and len(current)==60
    def criterion(name):
        d=arms[name]
        return (d['main']['passed'],d['main']['finished'],
                d['long']['passed'],d['long']['finished'],-d['overall']['seconds'])
    order=sorted(arms,key=criterion,reverse=True)
    name=order[0]
    return dict(name=name,settings=candidates[name],order=order,arms=arms,
          criterion='gates, then finishes at 1.6 s, then gates and finishes at 2 s, then time among successes across both',
          decision='The decision panels are select and expand. Screen and challenge are diagnostics. The transfers use joint settings, while separate selection gives each controller the same grid.')

def choose():
    from trial import CANDIDATES
    from dataclasses import asdict
    assert not Path('frozen.json').exists(),'Never change a frozen comparison'
    assert not list(Path('scores').glob('*.csv'))
    candidates={name:asdict(cfg) for name,cfg in CANDIDATES.items() if cfg is not None}
    selected={k:evaluate(candidates,k) for k in ACTORS}
    out=selected.pop('refined')
    for actor,choice in [('refined',out),*selected.items()]:
        print(actor,'choice',choice['name'],'overall',choice['arms'][choice['name']]['overall'])
        print('  common setting',out['name'],choice['arms'][out['name']]['overall'])
    out['independent']=selected
    for k,v in [('candidates',candidates),('chosen',out)]:
        Path(k+'.json').write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':choose()
