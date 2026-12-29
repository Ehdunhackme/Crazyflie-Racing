from pathlib import Path
import os, subprocess, mujoco
base=Path(mujoco.__file__).parent
lib=Path(os.getenv('RACE_DLL','race.dll')).resolve()
if os.name=='nt':
    link=[str(base/'mujoco.dll')]
else:
    link=['-fPIC',str(next(base.glob('libmujoco.so*'))),'-Wl,-rpath,'+str(base)]
subprocess.run(['g++','-O3','-ffast-math','-fopenmp','-std=c++17','-shared','-I',str(base/'include'),'race.cpp','rigid.cpp',*link,'-o',str(lib)],check=True)
print(lib)
