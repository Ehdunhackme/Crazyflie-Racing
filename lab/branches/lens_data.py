"""Development sanity check on the existing observer validation tracks.

Compare the error of the proposed *target at arrival* to the old targets.
The observer and quantile head have used this split for development. This
is not an additional test set or an independent estimate of racing gains.
"""
import csv
from pathlib import Path
import torch
from world import GateModel,sequence
from confidence_model import load,features,REFERENCE_V
from .lens import enclosing,SWING

@torch.no_grad()
def row_errors(seed,tracks,truth,length):
    gate=GateModel()
    gate.load_state_dict(torch.load(f'gate-320-{seed}.pt',map_location='cpu',weights_only=True))
    gate.eval()
    head=load(seed)
    for i in range(0,len(length),512):
        part=slice(i,i+512)
        z,t,d,p=sequence(tracks[part])
        n=len(z)
        # Same four deterministic prefixes used on validation by fit_envelope.
        positions=(length[part,None]*(torch.arange(4)+.5)[None,:]/4.).long().reshape(-1)
        rows=torch.arange(n).repeat_interleave(4)
        h=gate.gru(gate.encoder(z))[0][rows,positions]
        delta,v,c,w=gate.decode(h,d[rows,positions])
        state=p[rows,positions]+delta
        error=head(features(h,positions+1))
        base,cc,vv,ww=truth[part][rows].split([3,2,2,1],1)
        t0=t[rows,positions]-(state[:,:1]-base[:,:1])/REFERENCE_V
        mid=state[:,1:]-c
        for tick in (5,10,16,20,25):
            dt=tick*.1
            angle=ww*(t0+dt)
            real=base[:,1:]-cc+cc*angle.cos()+vv/ww*angle.sin()
            offset=c*(w*dt).cos()+(v/w)*(w*dt).sin()
            raw=mid+offset
            radius=error[:,1,tick,2]
            alpha,size=enclosing(offset,radius)
            target=raw-offset*alpha[:,None]
            e0=(real-raw).norm(dim=1)
            e1=(real-mid).norm(dim=1)
            e2=(real-target).norm(dim=1)
            both=(e0<=radius)&(e1<=SWING)
            assert (e2[both]<=size[both]+1.e-5).all()
            disjoint=offset.norm(dim=1)>radius+SWING
            yield tick,torch.stack([e0,e1,e2,(e0<=radius).float(),(e1<=SWING).float(),
                disjoint.float(),(alpha>0.).float(),(e2<=size).float()],1)

def run():
    torch.set_num_threads(1)
    tracks,truth,length,layout,valid=torch.load('observations.pt',weights_only=True,map_location='cpu')
    assert valid.sum()==7471 and not set(layout[valid].tolist())&set(layout[~valid].tolist())
    data=[a[valid] for a in (tracks,truth,length)]
    out=Path('branches/pilot/lens-forecast.csv')
    with out.open('x',newline='') as f:
        names='forecast midpoint adjusted'.split()
        log=csv.writer(f)
        log.writerow(['seed','horizon','n',*[a+'_'+b for a in names for b in ('mean','p975','far','outside')],
                      'coverage','midCoverage','disjoint','changed','enclosed'])
        for seed in range(162,167):
            panel={}
            for tick,z in row_errors(seed,*data):
                panel.setdefault(tick,[]).append(z)
            for tick,rows in panel.items():
                x=torch.cat(rows)
                assert len(x)==7471*4
                stats=[]
                for vals in x[:,:3].T:
                    stats.extend([vals.mean().item(),vals.quantile(.975).item(),
                                  int((vals>.5).sum()),int((vals>.595).sum())])
                log.writerow([seed,tick/10.,len(x),*stats,*x[:,3:].sum(0).long().tolist()])
            print(seed,'done',flush=True)
if __name__=='__main__':run()
