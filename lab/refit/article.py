"""Compact direct exports of the forecast, racing and timing data."""
import json
from .locks import DIR,verify,h
from .audit import check
from .layouts import PRIMARY
from .predictions import scores
from .report_recovery import alarms,braking
from .check_trace import describe as validation_trace
from .summarize_near import missed,describe
from .influence import FIELD
from .finish_curve import extract

def read(name):
    return json.loads((DIR/name).read_text(encoding='utf8'))

LABEL={
    'refit':'Paired RL','motion':'BPTT update','policy':'PPO update',
    'old':'Shared, joint','oldmotion':'Shared, BPTT','oldpolicy':'Shared, PPO',
    'prev':'Prior joint','prevmotion':'Prior BPTT','prevpolicy':'Prior PPO',
    'mpc':'MPC','reliable':'MPC, slower','dreamer':'DreamerV3',
    'ppoactor':'PPO','bpttactor':'BPTT','jointactor':'Paired RL alone',
    'swappolicy':'PPO, same settings','swapmotion':'BPTT, same settings',
    'original':'GRU only','history':'Six detections','shared':'Shared only',
    'learned':'Learned gain','nobrake':'Brake off','immediate':'Zero delay',
    'delayed':'400 ms delay','nominal':'400 ms, no allowance','standard':'Standard pace','guard':'Checked push','free':'Fixed push',
    'stale':'400 ms, stale only','allages':'400 ms, all readings','noend':'No finish cost',
    'raw':'Shared, brake off','refined':'Gain, brake off'
}
def subset(d,keys):return {k:d[k] for k in keys.split()}

def columns(p,main):
    rows=[]
    for name in p['order']:
        data=p['scores'][name]
        x=p['paired'][main].get(name)
        contrast=None if x is None else subset(x,'won lost both delta timeCI finishCI gates gateCI delta90 paired90CI paired90N')
        item=subset(data,'n gates total gateSD finished pct t90 t90CI forward seconds t90Finite gatesCI finishCI missed bounds timeout')
        control=subset(data['commands'],'offered used braked lateralPct decisions five ten')
        rows.append(dict(id=name,name=LABEL[name],nominee=name in ('refit','motion','policy'),
                           **item,commands=control,pair=contrast))
    study=p['influence']['full']
    lead=subset(study,'rank leaders field fitLeads fitTies layoutLeads layoutTies')
    lead.update(changes=len(study['changed']),gates=len(study['gates']),finishes=len(study['finishes']))
    return dict(speed=p['speed'],gap=p['gap'],rows=rows,lead=lead)

def movie():
    e=read('demo/example.json')
    clip=read('demo/'+e['primary']+'.json')
    t=e['start']/10
    u=[i+1 for i,row in enumerate(clip['crossings']) if t<=row[0]<(e['start']+e['gap'])/10 and row[4]>=0]
    example=None
    if (DIR/'miss/example.json').exists():
        x=read('miss/example.json')
        r=x['records'][x['primary']]
        example=dict(gate=int(r['gates'])+1,deficit=-float(r['miss_margin']),candidate=x['candidates'],
                seconds=float(r['time']),gap=x['gap']/10)
    return dict(rank=e['rank'],n=e['candidates'],start=t,passed=u,finish=clip['motion'][-1][0],
                count=len(e['records']),miss=example)

def article():
    check(full=True)
    lock=verify('test')
    r=read('results.json')
    m=r['main']
    assert m==lock['main']=='refit'
    grid=[columns(p,m) for p in r['panels']]
    core=r['panels'][0]
    assert (core['speed'],round(core['gap']*10))==PRIMARY
    first=list(FIELD)
    first=list(dict.fromkeys(first+[p['rows'][0]['id'] for p in grid]))
    lim=r['deadlines']
    deadline=[dict(id=k,name=LABEL[k],count=lim['finishedBy'][k][2],**lim['allFits'][k])
              for k in core['order'] if k!=m]
    denominator=deadline[0]['n']
    target=deadline[0]['left']
    assert all(x['left']==target and x['n']==denominator for x in deadline)
    deadline.insert(0,dict(id=m,name=LABEL[m],count=lim['finishedBy'][m][2],right=target,
        n=denominator,left=target,wins=0,losses=0,holm='',p='',allStartsPctDelta=0.,allStartsPctCI=[0.,0.]))
    logs=missed()
    diagnostics=dict(trace=validation_trace(),replayed=describe(logs),during=describe([z for z in logs if z['gap']<.5]),
        after=describe([z for z in logs if z['gap']>=.5]),passive=alarms(),
        additional=braking(DIR/'extra'),braking=braking())
    assert len({a['id'] for a in grid[0]['rows']})==len(lock['plans'])
    assert all(x['n']==7680 for p in grid for x in p['rows'])
    assert all(k in LABEL for k in lock['aliases'])
    doc=dict(main=m,curve=extract(r),panels=grid,deadline=deadline,outages=r['outages'],visible=first,sectors=r['sectors'],starts=r['attempts'],
        aliases=r['aliases'],prior=r['earlier'],setup=read('choices.json')['active'],
        best=core['order'][0],byCourse=core['scores'][m]['byCourse'],
        clip=movie(),timing=read('latency.json'),compute=read('compute.json'),
        forecast=scores(),diagnostics=diagnostics,layouts=r['layouts'],
        controllers=len(lock['plans']),firstGroup=core['influence']['all']['leaders'],source=h(DIR/'results.json'))
    with (DIR/'article.json').open('w',encoding='utf8') as f:
        json.dump(doc,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(doc['starts'],'starts, first row',doc['best'])
if __name__=='__main__':article()
