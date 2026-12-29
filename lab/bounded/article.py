"""Prepare small, row-addressable arrays for the website and the replay.

Every row can be traced back to a fixed entry in confirmation.json and the
independent audit. Never omit a losing nominee or promote the observed leader
to nominee. This is presentation code and cannot choose a checkpoint.
"""
from pathlib import Path
import json,csv,math
from .audit import check
from .lock import verify,sha
from .split import SEEDS,PRIMARY
from .metrics import DIR

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def small(d,names):return {k:d[k] for k in names.split()}

NAME={
 'mpc':'MPC','reliable':'MPC, slower','dreamer':'DreamerV3',
 'ppoactor':'PPO','bpttactor':'BPTT','jointactor':'Joint actor',
 'previous':'Joint + plan','previousbptt':'BPTT tuned','previousppo':'PPO tuned',
 'boxjoint':'Joint + box','boxmotion':'BPTT + box','boxppo':'PPO + box',
 'unbounded':'Remove box','uncapped':'Remove cap',
 'small':'Student + cap','smallpolicy':'PPO student + cap','smallmotion':'BPTT student + cap',
 'warm':'Imitation','warmmotion':'BPTT imitation','warmpolicy':'PPO imitation',
 'joint':'Paired RL','path':'Path only','event':'Cost only','clip':'Same start, PPO',
 'motion':'BPTT update','policy':'PPO update'
}
for name in ('joint','motion','policy','path','event','clip','warm'):
    NAME['preview'+name]=NAME[name]+' + preview'
    NAME['matched'+name]=NAME[name]+' + same preview'
def column(panel,main,nominees):
    speed=panel['speed']
    gap=panel['gap']
    rows=[]
    for method in panel['order']:
        values=panel['scores'][method]
        cmp=panel['paired'][main].get(method)
        d=small(values,'n gates total gateSD finished pct t90 t90CI forward seconds t90Finite')
        measure=small(values['commands'],'lateralPct ten five peakForward decisions closeFlight')
        paired=None if cmp is None else small(cmp,'won lost both delta timeCI finishCI gates gateCI delta90 paired90CI paired90N')
        rows.append(dict(id=method,name=NAME[method],nominee=method in nominees.values(),
           **d,commands=measure,pair=paired))
    return dict(speed=speed,gap=gap,rows=rows)

def article():
    check(full=True)
    manifest=verify('confirmation')
    results=read(DIR/'results.json')
    metrics=read(DIR/'compute.json')
    main=manifest['main']
    assert main==results['main']
    nominee=metrics['selection']['nominee']['choices']
    assert main==nominee['ours']
    table=[column(panel,main,nominee) for panel in results['panels']]
    meta=read(DIR/'example.json')
    assert main==meta['primary']
    pilot=read(DIR/'demo'/(main+'.json'))
    hits=[i+1 for i,c in enumerate(pilot['crossings']) if meta['start']/10<=c[0]<(meta['start']+meta['gap'])/10 and c[4]>=0]
    clip=dict(rank=meta['rank'],n=meta['candidates'],start=meta['start']/10,passed=hits,
              finish=pilot['motion'][-1][0],short=pilot['label'],count=len(meta['records']))
    core=results['panels'][0]
    assert (core['speed'],round(10*core['gap']))==PRIMARY
    times={}
    for base,others in [('joint','bpttactor ppoactor dreamer mpc reliable jointactor warm small path event clip motion policy uncapped previous'),
                        ('boxjoint','previous boxmotion boxppo unbounded joint'),
                        ('previewjoint','joint previewmotion previewpolicy previewwarm previewpath previewevent previewclip boxjoint previous')]:
        times[base]={}
        for key in others.split():
            times[base][key]=small(core['paired'][base][key],
               'won lost both delta timeCI gates gateCI finish finishCI delta90 paired90CI')
    r=core['scores'][main]
    nominal=core['paired'][main]
    d=results['deadlines']
    competitors=[k for k in core['order'] if k!=main]
    assert set(competitors)==set(d['allFits'])
    selected=list(dict.fromkeys(['mpc','reliable','dreamer','ppoactor','bpttactor','jointactor',
             'previous','warm','joint','boxjoint','previewjoint',nominee['bptt'],nominee['ppo'],main]))
    # Keep the observed leader of *each* cell visible without forcing the
    # reader to open a control table. Always identify the pre-test nominee.
    for p in table:
        name=p['rows'][0]['id']
        if name not in selected:selected.append(name)
    deadline=[dict(id=m,name=NAME[m],count=d['finishedBy'][m][2],**d['allFits'][m]) for m in competitors]
    deadline.insert(0,dict(id=main,name=NAME[main],count=d['finishedBy'][main][2],right=deadline[0]['left'],
       n=deadline[0]['n'],left=deadline[0]['left'],wins=0,losses=0,holm='',p='',allStartsPctDelta=0.,allStartsPctCI=[0.,0.]))
    params=metrics['byMethod'][main]
    exposure=read('branches/signals.json')
    from .tail import decomposition
    exposure['tail']=decomposition()
    for key in ('linearGrid','fittedGrid'):
        v=exposure[key]
        assert sum(sum(c) for c in v['counts'])+v['outside']==v['n']==exposure['total']['n']
    conf=read('branches/preview.json')['active']
    perfit={}
    for method in selected:
        item=core['scores'][method]
        perfit[method]=dict(finished=item['perSeed'],mean=item['gateMeans'])
    info=dict(method=main,name=NAME[main],primary=selected,nominees=nominee,panels=table,paired=times,
         test=exposure,deadline=deadline,sectors=results['sectors'],best=core['order'][0],byCourse=r['byCourse'],
         clip=clip,parameters=params,totals=results['totals'],starts=results['attempts'],
         failure=read(DIR/'failures.json')['example'],profile=conf['previewjoint'],bySeed=perfit,
         compute=small(metrics,'trainingSeconds selectionSeconds races initial updates plan selection counts'),
         latency=read(DIR/'latency.json'),source=sha(DIR/'results.json'))
    with (DIR/'article.json').open('w',encoding='utf8') as f:
        json.dump(info,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(main,info['name'],len(core['scores']),'rows,',results['attempts'],'starts,',info['best'],'highest observed')
if __name__=='__main__':article()
