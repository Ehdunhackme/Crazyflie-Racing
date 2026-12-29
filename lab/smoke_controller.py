"""Check the first update and each intervention on development lanes only."""
from racer import *
def smoke():
    sim=Fleet()
    sim.lib.set_gate_speed(C.c_double(2.))
    dump=sim.dump
    def deny(*args,**kw):raise RuntimeError("Ground-truth calls forbidden during this race")
    def observation(labels=False):
        if labels:deny()
        return dump()
    sim.dump=observation
    sim.lib.future_labels=sim.lib.targets=sim.lib.crossings=sim.lib.record=deny
    first=np.zeros(N,dtype=int)+4
    for name in [*ADDITIONAL,'refined','staticpos','direct','noage','norisk','noguard','firstplan',
                 'tunedppo','tunedmotion','awareppo','awaremotion','learned','fittedhead','sameclock','noanchor','nolateral','noprogress','nocruise']:
        w,net,p=components(name,62)
        h=[]
        def capture(t,s,g,u,k,live,a):
            assert torch.isfinite(a).all() and a.abs().max()<=1
            h.append((s.clone(),g.clone(),k.clone(),a.clone()))
        deploy(sim,w,net,1140000000,.12,first,np.full(N,16),p,callback=capture,mode=name,limit=11)
        if name=='refined':original=h
        if name=='staticpos':
            for k in range(4):
                assert torch.equal(h[k][3],original[k][3])
            for k in range(4,11):
                same=h[k][2]==h[3][2]
                assert same.any() and torch.equal(h[k][1][same,:,:3],h[3][1][same,:,:3])
                assert (h[k][1][:,:,3:7]==0.).all()
            assert (original[10][1][:,:,3:5]!=0.).any()
    # No controller should be able to infer the forced outage duration
    # before a new frame. Each start is identical until tick 20.
    w,net,p=components('refined',62)
    h=[]
    deploy(sim,w,net,1140000000,.12,first,np.full(N,20),p,callback=capture,mode='refined',limit=11)
    for j in range(11):
        assert all(torch.equal(x,z) for x,z in zip(h[j],original[j]))
    print('commands bounded, prefix pairing, label ban, unknown gap length and frozen forecasts OK')
if __name__=='__main__':smoke()
