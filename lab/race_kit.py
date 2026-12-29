"""Package the small CPU demo. Check every snapshot against the race lock."""
from pathlib import Path
from course import SEEDS
import hashlib,json,zipfile

SOURCES="""arrival build confidence_model course dev_reserve feedback fleet
governor mpc pilot race_one racer refine render replay reserve save_cases
spacing trial variants world test_camera test_physics""".split()
FILES="""race.cpp camera.h rigid.cpp quad.xml chosen.json backup.json camera-best.pt
confidence.csv forecast.js viewer.js assets/gray.js assets/cad.js assets/three.min.js
assets/hall.css assets/view.htm assets/THREE-LICENSE.txt assets/CRAZYFLOW-LICENSE.txt""".split()

def build():
    locked=json.loads(Path('frozen.json').read_text())['sha256']
    paths=[(Path('FLY.md'),'README.md')]
    for f in [*(m+'.py' for m in SOURCES),*FILES]:
        paths.append((Path(f),f))
    for s in SEEDS:
        for f in (f'gate-320-{100+s}.pt',f'flight-{s}/actor.pt',f'flight-{s}/selected.npy'):
            assert f in locked
            paths.append((Path(f),f))
    sums=[]
    target=Path('fly.zip')
    temp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,key in paths:
            assert p.is_file() and not p.is_symlink()
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if key in locked:assert locked[key]==h,key
            sums.append(h+'  '+key+'\n')
            z.write(p,key)
        z.writestr('SHA256SUMS',''.join(sums))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist())==len(sums)+1
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,key=line.split('  ',1)
            assert hashlib.sha256(z.read(key)).hexdigest()==h
    temp.replace(target)
    print(target,len(sums),'files',target.stat().st_size,'bytes')

if __name__=='__main__':build()
