"""Compile the training-only simulator. Never overwrite the scoring binary."""
from pathlib import Path
import os,subprocess
import mujoco
target=Path(os.environ.get('BRANCH_DLL','branches/fork.dll' if os.name=='nt' else 'branches/fork.so')).resolve()
assert target!=Path(os.environ.get('RACE_DLL','race.dll')).resolve()
assert target.name in ('fork.dll','fork.so','fork-test.dll','fork-test.so')
base=Path(mujoco.__file__).parent
link=[str(base/'mujoco.dll')] if os.name=='nt' else ['-fPIC',str(next(base.glob('libmujoco.so*'))),'-Wl,-rpath,'+str(base)]
subprocess.run(['g++','-O3','-ffast-math','-fopenmp','-std=c++17','-shared','-I',
    str(base/'include'),'branches/fork.cpp','rigid.cpp',*link,'-o',str(target)],check=True)
print('Compiled',target.name)
