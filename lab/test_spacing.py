"""Test geometry/turn corrections on development data before any confirmation runs."""
from racer import *
from spacing import geometry,Lookahead,Vertical
from calibrate import VALID

def test(label,chooser,turns,cases,stage):
    sim=Fleet()
    models={}
    with open(f'{stage}-{label}.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['seed','mode','base','speed','span','gates','finish','bounds','miss','sum_time','q10','min','trial','outcome','clearance','elapsed'])
        for mode,seed,base,speed,span,lane in cases:
            if (mode,seed) not in models:models[mode,seed]=components(mode,seed)
            w,a,p=models[mode,seed]
            sim.lib.set_gate_speed(C.c_double(speed))
            start=time.monotonic()
            result,_=control(sim,w,a,base,.12,starts(base),np.full(N,span),p,mode=mode,
                geometry=chooser,reserve_turn=turns)
            ok=result[:,1]==1
            allc=hits(sim)
            c=allc[allc[:,:,0]>0,4]
            tag=allc[lane]
            row=[seed,mode,base,speed,span,int(result[:,2].sum()),int(ok.sum()),int((result[:,1]==2).sum()),
                 int((result[:,1]==3).sum()),float(result[ok,3].astype(float).sum()),float(np.quantile(c,.10)),
                 float(c.min()),base+lane*7211,int(result[lane,1]),float(tag[tag[:,0]>0,4].min()),
                 time.monotonic()-start]
            wr.writerow(row);f.flush()
            print(label,mode,seed,base,span,row[5],row[6],round(row[9]/row[6],4),row[13],round(row[14],3),flush=True)

opts={'bias30':(partial(geometry,blend=.30),Vertical()),'bias60':(partial(geometry,blend=.60),Vertical()),
       'bias100':(partial(geometry,blend=1.),Vertical()),'up':(None,Vertical()),'bias50':(partial(geometry,blend=.50),Vertical(.25)),
       'existing':(None,None),'plane':(geometry,None),'turn':(None,Lookahead()),
       'both':(geometry,Lookahead()),'mild':(geometry,Lookahead(.35,.35)),
       'early':(geometry,Lookahead(.65,.23))}

if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='screen':
        cases=[('refined',63,1172000000,2.,16,27),('refined',66,1174000000,1.5,16,47)]
    elif stage in ('check','checkppo','checkmotion'):
        mode=dict(check='refined',checkppo='tunedppo',checkmotion='tunedmotion')[stage]
        cases=[(mode,k,b,v,16,0) for k in SEEDS for b,v in VALID]
    elif stage in ('gap','gapppo','gapmotion'):
        mode={'gap':'refined','gapppo':'tunedppo','gapmotion':'tunedmotion'}[stage]
        cases=[(mode,k,b,2.,20,0) for k in [62,65] for b in [1150000000,1152000000,1154000000,1156000000]]
    else:raise ValueError(stage)
    for label in sys.argv[2:]:test(label,*opts[label],cases,stage)
