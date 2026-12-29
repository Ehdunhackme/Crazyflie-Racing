"""The two endpoints of the behavior mixture must be exact."""
from apprentice import *
from racer import deploy

def check():
    seed=62;testcase=1140000000
    role=teacher(NAMES[0],seed,not Path('chosen.json').exists())
    mode,w,net,p,cfg=role
    sim=Fleet()
    def deny(*_):raise AssertionError('Ground truth accessed by a policy')
    sim.lib.future_labels=sim.lib.targets=sim.lib.crossings=sim.lib.record=deny
    spans=np.full(N,16)
    # Query the teacher but let the student make every decision.
    ref,_=gather(sim,role,net,testcase,2.,spans,1.,False)
    hist=[]
    def collect(t,s,g,u,k,live):
        if t<200 and live.any():hist.append(feature(g,s,u)[live].half())
    real,_=fly(sim,w,net,testcase,.12,starts(testcase),spans,callback=collect)
    assert np.array_equal(real,ref),np.abs(real-ref).max()
    got,pack=gather(sim,role,net,testcase,2.,spans,1.)
    assert np.array_equal(got,ref)
    assert torch.equal(torch.cat(hist),pack[:,:D])
    # Run the unmodified teacher and compare all of its saved labels.
    labels=[]
    def record(t,s,g,u,k,live,act):
        if t<200 and live.any():labels.append(act[live].half())
    if not Path('chosen.json').exists():
        import racer
        racer.choice=lambda *a:cfg
    actual,_=deploy(sim,w,net,testcase,.12,starts(testcase),spans,p,mode=mode,callback=record)
    expected,target=gather(sim,role,net,testcase,2.,spans,0.)
    assert np.array_equal(actual,expected)
    assert torch.equal(torch.cat(labels),target[:,D:])
    print('Mixture endpoints, raw actor inputs, planner labels and oracle ban agree.',len(pack),len(target))
if __name__=='__main__':check()
