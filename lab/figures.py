"""Generate the plotted data from fixed checkpoints and recorded speed trials."""
from racer import *
from harmonic import predict as bank

@torch.no_grad()
def examples():
    sim=Fleet()
    w,net,par=components('refined',62)
    base=1338000000
    plots=[]
    for speed in [1.,1.5,2.]:
        sim.lib.set_gate_speed(C.c_double(speed))
        # Observe through t=2.0 s. Predict the next 20 readings in one shot.
        truth=[];ego=[];forecast=[];other=[];prefix=[];lanes=torch.arange(N)
        def capture(t,s,g,u,k,live,action):
            nonlocal gate_ids,eligible
            if t<=20:prefix.append(sim.dump().numpy())
            if t<20 or t>40:return
            if t==20:
                gate_ids=k[:,None]+torch.arange(2)
                eligible=live & (g[:,:,-2]>0).all(1)
                i,j=torch.where(eligible[:,None].expand(-1,2))
                means=bank(prefix,i.tolist(),gate_ids[i,j].tolist())
                ref=torch.zeros(21,N,2,3)
                ref[:,i,j]=torch.tensor(means,dtype=torch.float32)
                other.extend(ref)
                # Pure observer output, before changing a planner's aim.
                history=torch.zeros(N,8,W)
                for frame in prefix:history=observe_world(w,history,torch.from_numpy(frame))
                state=pair(history,k)
                forecast.append(state[:,:,:3])
                for _ in range(20):
                    state=w.step(state)
                    forecast.append(state[:,:,:3])
            labels=sim.dump(True)[1]
            truth.append(labels[lanes[:,None],gate_ids.clamp(max=7),:3])
            ego.append(s[:,:3])
            eligible &= live
        gate_ids=eligible=None
        deploy(sim,w,net,base,.12,np.full(N,21),np.full(N,20),par,callback=capture,limit=40)
        pred=torch.stack(forecast);actual=torch.stack(truth)
        # Rank by full 3-D gate error. Subtract the same logged vehicle trajectory
        # from both curves for visualization only, after forecasting and scoring.
        rms=(pred-actual).square().sum(-1).mean((0,2)).sqrt()
        pool=torch.where(eligible)[0]
        i=pool[rms[pool].argsort()[len(pool)//2]].item()
        offset=torch.stack(ego)[:,i,None,:]
        data=dict(speed=speed,course=base+i*7211,eligible=len(pool),rmse=round(rms[i].item(),4),
                  gates=(gate_ids[i]+1).tolist())
        for name,x in [('truth',actual),('pred',pred),('bank',torch.stack(other))]:
            data[name]=(x[:,i]-offset).transpose(0,1).numpy().round(5).astype(float).round(5).tolist()
        print(speed,len(pool),i,data['gates'],data['rmse'])
        plots.append(data)
    return plots

if __name__=='__main__':
    Path('panels.json').write_text(json.dumps(examples(),indent=1))
