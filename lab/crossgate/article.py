"""Compact direct exports of the forecast, racing and timing data."""
import json
from .seal import DIR,verify,h
from .audit import check
from .layouts import PRIMARY

def read(name):
    return json.loads((DIR/name).read_text(encoding='utf8'))

LABEL={
    'shared':'Paired RL','motion':'BPTT update','policy':'PPO update',
    'old':'Prior joint','oldmotion':'Prior BPTT','oldpolicy':'Prior PPO',
    'mpc':'MPC','reliable':'MPC, slower','residual':'Paired RL alone',
    'dreamer':'DreamerV3','ppoactor':'PPO','bpttactor':'BPTT','jointactor':'Original joint',
    'swapwarm':'Imitation','swapclip':'Swap to PPO loss','swappath':'Path only',
    'swapevent':'Cost only','swappolicy':'PPO, same pace','swapmotion':'BPTT, same pace',
    'masked':'Context masked','isolated':'Isolated retrain','original':'Original decoder',
    'noend':'No finish cost','noearly':'No early push','neither':'Neither push',
    'noswitch':'Base preview','reserve':'Limited push','fixed':'Fixed push'
}
def subset(d,keys):return {k:d[k] for k in keys.split()}

def columns(p,main):
    rows=[]
    for name in p['order']:
        data=p['scores'][name]
        x=p['paired'][main].get(name)
        contrast=None if x is None else subset(x,'won lost both delta timeCI finishCI gates gateCI delta90 paired90CI paired90N')
        item=subset(data,'n gates total gateSD finished pct t90 t90CI forward seconds t90Finite')
        control=subset(data['commands'],'offered used lateralPct decisions five ten')
        rows.append(dict(id=name,name=LABEL[name],nominee=name in ('shared','motion','policy'),
                           **item,commands=control,pair=contrast))
    study=p['influence']['full']
    lead=subset(study,'rank leaders field fitLeads fitTies layoutLeads layoutTies')
    lead.update(changes=len(study['changed']),gates=len(study['gates']),finishes=len(study['finishes']))
    return dict(speed=p['speed'],gap=p['gap'],rows=rows,lead=lead)

def forecast(f):
    core=[]
    for p in f['panels']:
        if p['byCount']!='all' and p['slot']!=2:continue
        x,=[c for c in p['cells'] if c['seconds']==2. and c['measure']=='xyz']
        fields=subset(p,'speed slot byCount n courses statuses')
        values={name:subset(r,'mean ci above') for name,r in x['values'].items()}
        contrasts={name:subset(r,'mean ci') for name,r in x['contrasts'].items()}
        periods=[]
        for metric in ('xyz','arrival'):
            series=sorted((q for q in p['cells'] if q['measure']==metric),key=lambda r:r['seconds'])
            assert [item['seconds'] for item in series]==[0.,.5,1.,1.6,2.]
            for item in series:
                periods.append(dict(metric=metric,seconds=item['seconds'],
                    values={m:subset(v,'mean above') for m,v in item['values'].items()},
                    paired={m:subset(v,'mean ci') for m,v in item['contrasts'].items()}))
        core.append(dict(**fields,values=values,paired=contrasts,periods=periods))
    return core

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
    assert m==lock['main']=='shared'
    grid=[columns(p,m) for p in r['panels']]
    core=r['panels'][0]
    assert (core['speed'],round(core['gap']*10))==PRIMARY
    first=['shared','motion','policy','old','oldmotion','oldpolicy','dreamer','mpc','reliable','ppoactor','bpttactor','jointactor','residual']
    first=list(dict.fromkeys(first+[p['rows'][0]['id'] for p in grid]))
    lim=r['deadlines']
    deadline=[dict(id=k,name=LABEL[k],count=lim['finishedBy'][k][2],**lim['allFits'][k])
              for k in core['order'] if k!=m]
    denominator=deadline[0]['n']
    target=deadline[0]['left']
    assert all(x['left']==target and x['n']==denominator for x in deadline)
    deadline.insert(0,dict(id=m,name=LABEL[m],count=lim['finishedBy'][m][2],right=target,
        n=denominator,left=target,wins=0,losses=0,holm='',p='',allStartsPctDelta=0.,allStartsPctCI=[0.,0.]))
    doc=dict(main=m,panels=grid,deadline=deadline,outages=r['outages'],visible=first,sectors=r['sectors'],starts=r['attempts'],
        aliases=r['aliases'],prior=r['earlier'],setup=read('choices.json')['active'],
        best=core['order'][0],byCourse=core['scores'][m]['byCourse'],
        clip=movie(),timing=read('latency.json'),compute=read('compute.json'),
        forecast=forecast(read('forecasts.json')),source=h(DIR/'results.json'))
    with (DIR/'article.json').open('w',encoding='utf8') as f:
        json.dump(doc,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(doc['starts'],'starts, first row',doc['best'])
if __name__=='__main__':article()
