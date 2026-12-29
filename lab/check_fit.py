"""Compare one selected gradient rule against the original on the selection set."""
import sys
from calibrate import *
if __name__=='__main__':
    seed=int(sys.argv[1])
    folder=Path('weighted-0.3')/f'flight-{seed}'
    w=load_world(weights(seed))
    net=load_actor(folder/'actor.pt')
    sim=Fleet()
    out=folder/'screen.csv'
    with out.open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['base','speed','n','gates','finish','time','bounds','miss','decisions','q10','wall'])
        tic=time.monotonic()
        for b,v in VALID:
            row=measure(sim,w,net,params(),b,v,16)
            wr.writerow([b,v,*row,time.monotonic()-tic])
            f.flush()
            print(seed,b,int(row[1]),int(row[2]),round(row[3]/row[2],3),flush=True)
