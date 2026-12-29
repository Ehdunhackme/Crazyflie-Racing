"""Check the deployed low-rank crossing solve against a dense LS solve."""
from feedback import correct,params,project,step_response,torch,np
from arrival import Arrival,Settings

def compare():
    rng=np.random.default_rng(101)
    batch,steps=41,14
    times=rng.uniform(.05,1.4,(batch,2)).astype(np.float32)
    times.sort(axis=1)
    times[::3,1]=0.
    times[-2:]=0.
    e=rng.uniform(-.34,.34,(batch,2,2)).astype(np.float32)
    slopes=rng.uniform(-.8,.8,(batch,2,2)).astype(np.float32)
    p=params(rng.normal(size=(batch,16)),n=batch)
    a=torch.from_numpy(rng.uniform(-1,1,(batch,3)).astype(np.float32))
    preference=rng.uniform(0.,.5,batch).astype(np.float32)
    original=correct(a,times,e,slopes,p)
    assert torch.equal(original,correct(a,times,e,slopes,p,prefer=preference*0))
    for desired in [None,preference]:
        output=correct(a,times,e,slopes,p,prefer=desired)
        dense=[]
        for i in range(batch):
            gain,ld,forward,second=p[i,7:11].tolist()
            # Construct the full weighted linear system gate by gate.
            lhs,rhs=[],[]
            for m in [0,1]:
                for r in [0,1]:
                    row=np.zeros((steps,3))
                    for j in range(steps):
                        t=times[i,m].item()-.1*j-np.array([0.,.1])
                        f=lambda lag:-6.*np.diff(step_response(t,lag,.18)[0]).item()
                        row[j,0]=forward*slopes[i,m,r].item()*f(.115)
                        row[j,r+1]=f([.115,.024][r])
                    w=np.sqrt([1.,second][m])
                    lhs.append(w*row.ravel());rhs.append(w*e[i,m,r])
            d=np.zeros((steps,3))
            if desired is not None:d[:,0]=desired[i]*np.exp(-.54*np.arange(steps))
            ridge=np.exp(.5*ld)
            solution=np.linalg.lstsq(np.vstack((lhs,ridge*np.eye(3*steps))),
                       np.concatenate((rhs,ridge*d.ravel())),rcond=None)[0]
            solution[0]*=forward
            dense.append(gain*solution[:3].clip(-.35,.35))
        expected=project(a+torch.tensor(np.array(dense),dtype=a.dtype),p[:,0],p[:,1])
        diff=float((expected-output).abs().max())
        print('LS and 4x4 correction agree',diff,flush=True)
        assert diff<2.e-6

def supported():
    v=Arrival(62,Settings(mix=0.,progress=.20,terminal=.45))
    x=torch.zeros(7,17)
    n=torch.zeros(7,2,dtype=torch.long)+4
    age=torch.zeros(7,2);risk=torch.zeros(7,2)
    n[0,1]=0;age[1,0]=.5;risk[2,1]=1.
    t=np.ones((7,2));t[3,0]=0.;t[4,1]=0.
    e=np.zeros((7,2,2));e[5,0,0]=.8
    v.transition=n,age,None,risk
    k=torch.zeros(7,dtype=torch.long);k[4]=7
    np.testing.assert_allclose(v.preferred(x,k,t,e),[0.,0.,0.,0.,.45,0.,.20])
    print('progress requires evidence, clearance and predicted crossing')

if __name__=='__main__':compare();supported()
