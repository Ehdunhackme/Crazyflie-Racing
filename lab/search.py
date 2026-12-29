"""Learn the 16 feedback coefficients with paired policy perturbations.

An episode uses one parameter vector. The two signs always see the same
layout, dropout pattern, wind and initial state. Margin labels are used in
the training return only, after the flight has terminated.
"""
from feedback import *
from course import SEEDS
import argparse

def evaluate(sim,w,net,base,speed,p,span=16):
    sim.lib.set_gate_speed(C.c_double(speed))
    r,_=race(sim,w,net,base,.12,starts(base),np.full(N,span),p)
    m=hits(sim)
    ok=r[:,1]==1
    d=m[:,:,4]
    reached=m[:,:,0]>0
    charge=(np.logaddexp(0,16*(.34-d))/16*reached).sum(1)
    score=np.where(ok,r[:,3],10.+.45*(8-r[:,2]))+8.0*charge
    assert np.isfinite(score).all()
    decisions=int(np.ceil(r[:,3]*10.-1.e-4).sum())
    return score,dict(n=N,decisions=decisions,finish=int(ok.sum()),gates=int(r[:,2].sum()),
            time=float(r[ok,3].sum()),first=int((r[:,2]==0).sum()),bounds=int((r[:,1]==2).sum()),
            exposure=float(charge.sum()),cost=float(score.sum()))

def validate(sim,w,net,theta,pilot):
    batches=[(1170000000,2.),(1172000000,2.)]
    if not pilot:batches.extend([(1174000000,1.5),(1176000000,2.)])
    rows=[evaluate(sim,w,net,b,s,params(theta))[1] for b,s in batches]
    return {key:sum(r[key] for r in rows) for key in rows[0]}

def model(seed,mode):
    w=load_world(weights(seed if seed in SEEDS else 62))
    net=load_actor(('width/' if H==96 else '')+f'{mode}-{seed}/actor.pt')
    return w,net

def learn(seed,mode,steps,pilot):
    sim=Fleet();w,net=model(seed,mode)
    np.random.seed(741+seed)
    rng=np.random.default_rng(819+seed)
    folder=Path(('width/' if H==96 else '')+f'{mode}-{seed}')
    tag='caution-' if pilot else ''
    theta=np.zeros(len(KEYS),np.float64)
    m,v=np.zeros_like(theta),np.zeros_like(theta)
    tic=time.perf_counter()
    with open(folder/(tag+'search.csv'),'w',newline='') as f,open(folder/(tag+'validation.csv'),'w',newline='') as val:
        wr=csv.writer(f)
        wr.writerow(['iteration','base','speed','span','sigma','starts','decisions','finishes','gates','sum_time','sum_exposure','loss','grad','wall',*KEYS])
        logger=csv.writer(val);best=None
        for step in range(steps+1):
            if step%6==0 or step==steps:
                metrics=validate(sim,w,net,theta,pilot)
                if step==0:logger.writerow(['step',*metrics,'mean_time','wall',*KEYS])
                mean=metrics['time']/max(1,metrics['finish'])
                rank=(metrics['gates'],metrics['finish'],-mean)
                if best is None or best<rank:
                    best=rank
                    np.save(folder/(tag+'feedback.npy'),theta)
                logger.writerow([step,*metrics.values(),mean,time.perf_counter()-tic,*theta]);val.flush()
                print(seed,mode,'val',step,*rank,'starts',metrics['n'],'elapsed',round(time.perf_counter()-tic),flush=True)
            if step==steps:break
            # One 128-lane batch of independent directions, evaluated twice.
            eps=rng.normal(size=(N,len(theta)))
            sigma=.38-.19*step/steps
            # Keep pilot, actor collection, optimization and validation disjoint.
            base=320000000+step*1300000 if pilot else 1190000000+step*1300000
            speed=[2.,1.5,2.,2.,0.,2.][step%6]
            gap=[16,16,20,16,16,16][step%6]
            plus,x=evaluate(sim,w,net,base,speed,params(theta+sigma*eps),gap)
            minus,y=evaluate(sim,w,net,base,speed,params(theta-sigma*eps),gap)
            # Winsorize the paired difference to limit single start leverage.
            diff=(plus-minus).clip(-3.,3.)
            grad=(diff[:,None]*eps).mean(0)/(2*sigma)
            m=.80*m+.2*grad;v=.95*v+.05*grad**2
            lr=.105*(1-.6*step/steps)
            theta-=lr*(m/(1-.8**(step+1)))/((v/(1-.95**(step+1)))**.5+1.e-4)
            theta=np.clip(theta,np.maximum(-2.5,(LOW-CENTER)/SCALE),np.minimum(2.5,(HIGH-CENTER)/SCALE))
            score=np.mean((plus+minus)/2)
            wr.writerow([step+1,base,speed,gap,sigma,*[x[k]+y[k] for k in ('n','decisions','finish','gates','time','exposure')],
                         score,np.linalg.norm(grad),time.perf_counter()-tic,*theta]);f.flush()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('--mode',choices=('flight','ppo','motion','critic'),default='flight')
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    learn(args.seed,args.mode,args.steps,args.pilot)
