"""Platform parity audit. Never used by any policy."""
from course import *
from fleet import *
sim=Fleet()
out={}
for base in BASES:
    for speed in [0.,1.,1.5,2.]:
        sim.lib.set_gate_speed(C.c_double(speed))
        sim.sensor(1,.12);sim.window(starts(base),np.full(128,16))
        sim.reset(base,1.)
        x,y=sim.dump(True)
        tag=str(base)+'_'+str(speed)
        out[tag+'_initial']=x.numpy()
        out[tag+'_targets']=y.numpy()
        for t in range(10):
            sim.advance(torch.tensor([[.13,.07,.02]],dtype=torch.float32).repeat(128,1),False)
        x,y=sim.dump(True)
        out[tag+'_step10']=x[:,:17].numpy()
        out[tag+'_gate10']=y.numpy()
np.savez_compressed(sys.argv[1],**out)
if len(sys.argv)>2:
    b=np.load(sys.argv[2])
    for field in ('initial','targets','step10','gate10'):
        vals=[abs(out[k]-b[k]) for k in out if k.endswith('_'+field)]
        print(field,'max difference',np.max(vals),'mean absolute difference',np.mean(vals))
