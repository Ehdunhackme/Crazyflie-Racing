"""Earlier 320-unit policy with its original planner and camera estimator."""
from pathlib import Path
import os,sys
from course import *
dest=Path('scores').resolve()
dest.mkdir(exist_ok=True)
folder=Path('previous') if Path('previous').exists() else Path('../coupled')
os.environ['RACE_DLL']=str(Path(os.environ.get('RACE_DLL','race.dll')).resolve())
os.chdir(folder)
sys.path.insert(0,str(Path.cwd()))
from planned import *
sim=Fleet()
w=load_world()
for seed in SEEDS:
    net=load_actor(f'flight-{seed}/actor.pt')
    file=dest/f'previous-{seed}.csv'
    if file.exists():continue
    with file.with_suffix('.tmp').open('w',newline='') as stream:
        log=csv.writer(stream);log.writerow(HEADER)
        for speed,span in CONDITIONS:
            if span!=16:continue
            sim.lib.set_gate_speed(C.c_double(speed))
            for base in BASES:
                planned(sim,w,net,base,.12,starts(base),np.full(N,span))
                emit(log,sim,'previous',seed,base,speed,span)
                stream.flush()
    file.with_suffix('.tmp').replace(file)
    print(seed,'done',flush=True)
