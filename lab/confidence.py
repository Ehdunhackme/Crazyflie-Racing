"""Empirical transverse forecast uncertainty from held-out calibration tracks."""
from pilot import *
from course import SEEDS

@torch.no_grad()
def tabulate(net,data):
    e,y,n=data
    grid=.1*torch.arange(31)
    z,t,d,p=sequence(e)
    states=[]
    for chunk in z.split(768):
        states.append(net.gru(net.encoder(chunk))[0])
    hs=torch.cat(states)
    profiles=[];counts=[]
    for prefix in range(1,17):
        k=prefix-1
        active=n>=prefix
        i=torch.where(active)[0]
        counts.append(len(i))
        corr,v,c,w=net.decode(hs[i,k],d[i,k])
        aim=p[i,k]+corr
        theta=(grid*w).unsqueeze(-1)
        pred=(aim[:,1:]-c)[:,None]+theta.cos()*c[:,None]+theta.sin()*(v/w)[:,None]
        base,cc,vv,ww=y[i].split([3,2,2,1],1)
        angle=((t[i,k]+grid)*ww).unsqueeze(-1)
        target=(base[:,1:]-cc)[:,None]+angle.cos()*cc[:,None]+angle.sin()*(vv/ww)[:,None]
        err=(pred-target).norm(dim=-1)
        profiles.append(torch.quantile(err,torch.tensor([.50,.80,.90,.95]),dim=0))
    return torch.stack(profiles),counts

def run():
    events,lab,lens,layout,val=torch.load('observations.pt',weights_only=True)
    data=(events[val],lab[val],lens[val])
    del events,lab,lens,layout
    with open('confidence.csv','w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['seed','sightings','examples','horizon','p50','p80','p90','p95'])
        for seed in SEEDS:
            profiles,counts=tabulate(load_world(weights(seed)),data)
            for j,table in enumerate(profiles):
                for i,q in enumerate(table.T):
                    log.writerow([seed,j+1,counts[j],i/10,*np.round(q.numpy(),6)])
            f.flush()
            print(seed,profiles[[0,1,2,3,5,7,11,15],2,20].numpy().round(3),flush=True)
if __name__=='__main__':run()
