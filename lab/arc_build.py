"""Compile a separate motion-amplitude intervention. Leave the main library untouched."""
from pathlib import Path
import os,sys,tempfile,shutil,subprocess
ROOT=Path(__file__).resolve().parent
LIB=ROOT/('arc.dll' if os.name=='nt' else 'arc.so')
def build():
    if LIB.is_symlink():raise RuntimeError('Do not build through a symlink')
    src=(ROOT/'race.cpp').read_text()
    anchor='  if(gateSpeed>0)for(auto &g:r.g)g.f=gateSpeed/g.a;'
    assert src.count(anchor)==1
    assert src.count('static double gateSpeed=0.;')==1
    src=src.replace('static double gateSpeed=0.;','''static double gateSpeed=0.;
static double amplitudeMultiplier=1.;
API void set_excursion(double v){amplitudeMultiplier=v;}''')
    src=src.replace(anchor,'''  for(auto &g:r.g){
    g.a*=amplitudeMultiplier;
    g.b*=amplitudeMultiplier;
  }
'''+anchor)
    with tempfile.TemporaryDirectory(dir=ROOT) as stage:
        scratch=Path(stage)
        for f in ('rigid.cpp','camera.h','build.py'):shutil.copy2(ROOT/f,scratch/f)
        (scratch/'race.cpp').write_text(src)
        target=scratch/LIB.name
        env=dict(os.environ,RACE_DLL=str(target))
        subprocess.run([sys.executable,'-s','-B','build.py'],cwd=scratch,env=env,check=True,stdout=subprocess.DEVNULL)
        assert target.is_file()
        target.replace(LIB)
    print('Built separate',LIB.name)

if __name__=='__main__':build()
