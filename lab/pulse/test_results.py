"""Synthetic fixtures in a temporary directory. Do not read any trial scores."""
import csv,tempfile
from pathlib import Path
import numpy as np
from course import HEADER
from bounded.metrics import Panel,Crossed
from bounded.sectors import split
from bounded.results import panel
from bounded.audit import audit_margins,audit_delta
from .layouts import PRIMARY,GRID
from .logs import ORDER,readfile
from .register import setup,MAIN
from .validation import OPTIONS,option
from .results import identity
from .audit import functions

def registration():
    from itertools import product
    from refit.locks import verify
    prior=verify('test')
    counts=[]
    for combo in product(OPTIONS,repeat=3):
        winners={k:option(k,q) for k,q in zip(('joint','motion','policy'),combo,strict=True)}
        plans,aliases,pairs=setup(winners,prior)
        assert len({str(p['spec']) for p in plans.values()})==len(plans)
        assert set(aliases.values())==set(plans)
        assert all(PRIMARY in rec['cells'] for rec in plans.values())
        assert all(plans[k]['cells']==list(GRID) for k in (MAIN,'motion','policy','old','oldmotion','oldpolicy','mpc','reliable',
                'ppoactor','bpttactor','jointactor','dreamer'))
        assert aliases[combo[0]]==MAIN
        assert (aliases['swappolicy']=='policy')==(combo[0]==combo[2])
        assert (aliases['swapmotion']=='motion')==(combo[0]==combo[1])
        assert (aliases['nopulse']=='old')==(combo[0] in ('pace','room'))
        assert len({frozenset(p) for p in pairs})==len(pairs)
        assert set(plans)-{MAIN}=={k for a,k in pairs if a==MAIN}
        counts.append(sum(len(v['cells']) for v in plans.values()))
    print(len(counts),'possible searches,',min(counts),max(counts),'cells')

def check_file():
    with tempfile.TemporaryDirectory() as path:
        file=Path(path)/'t.csv'
        with file.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(HEADER)
            for course,t in ORDER:w.writerow(['t',62,course,*PRIMARY,t,1,8,7.5,32.,''])
        raw=readfile(file,'t',62,[PRIMARY])
        assert set(raw)=={PRIMARY} and raw[PRIMARY].shape==(2048,4)
        try:readfile(file,'t',63,[PRIMARY])
        except AssertionError:pass
        else:raise RuntimeError('wrong seed accepted')
        txt=file.read_text()
        file.write_text(txt.replace(',7.5,',',7.506,',1))
        try:readfile(file,'t',62,[PRIMARY])
        except AssertionError:pass
        else:raise RuntimeError('off tick time accepted')

def fixtures():
    s,n=5,12
    def trial(seconds,fail):
        raw=np.tile(np.array([8.,1.,seconds,32.]),(s,n,1))
        raw[1,fail]=[6.,3.,6.,24.]
        q=Panel(raw)
        q.clock=np.tile(np.arange(1,9)*160,(s,n,1))
        q.clock[:,:,7]=np.rint(q.time*200)
        q.clock[1,fail,6:]=0
        q.commands=dict(offered=0,used=0,braked=0)
        records=[(int(k),int(label),float(t),float(x/t)) for k,label,t,x in raw.reshape(-1,4)]
        return q,records
    a,ar=trial(7.2,1)
    b,br=trial(7.3,8)
    boot=Crossed(n,s,48)
    sample={MAIN:a,'ref':b}
    a.commands.update(decisions=3600,pace_throttle=65,pace_slow=2,pace_eligible=1000,
        pace_blocked=0,pace_steerCheck=0,pace_steered=0,pace_changed=124)
    m=dict(main=MAIN,aliases=dict(pulse=MAIN,ref='ref'),
           plans={MAIN:{'spec':{'pulse':{'forward':'learned','room':False,'turn':False}}},
                      'ref':{'spec':{'new':{'lag':-1}}}})
    identity(sample,m)
    z=panel(PRIMARY,{k:{PRIMARY:v} for k,v in sample.items()},boot,{MAIN:['ref']})
    audit_margins(ar,z['scores'][MAIN],n)
    audit_delta(ar,br,z['paired'][MAIN]['ref'])
    blocks=split(sample,MAIN,boot)['ref']
    assert blocks['both']==58 and np.allclose([k['seconds'] for k in blocks['parts']],[0.,0.,0.,-.1])
    from crossgate.outages import report
    from .audit import check_outages
    pairs={cell:(a,ar) if cell[1]>=16 else (b,br) for cell in GRID}
    order=[(3000+i,round(4.2*10)) for i in range(n)]
    out=report({MAIN:{k:v[0] for k,v in pairs.items()}},MAIN,order,boot)
    check_outages(out,MAIN,{k:{MAIN:v[1]} for k,v in pairs.items()},order)
    b.commands['braked']=1
    try:identity(sample,m)
    except AssertionError:pass
    else:raise RuntimeError('accepted a correction with the brake off')
    b.commands['braked']=0
    a.commands['pace_blocked']=1
    try:identity(sample,m)
    except AssertionError:pass
    else:raise RuntimeError('accepted a blocked pulse without the check')
    assert functions().HERE.name=='pulse'

if __name__=='__main__':
    registration()
    check_file()
    fixtures()
    print('Synthetic registrations, identities, timing, score and gate splits passed.')
