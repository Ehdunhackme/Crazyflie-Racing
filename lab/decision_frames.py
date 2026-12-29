"""Exact stopped frames sampled at the control rate from the shipped movie."""
import sys, subprocess,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from pulse.audit_video import sensor,array
src=Path("../Race.mp4")
out=Path("decision-frames.json")
assert not out.exists()
flight=json.loads(Path("pulse/demo/pulse.json").read_text(encoding="utf8"))
n=len(flight["images"])
assert n==71
cmd=["ffmpeg","-v","error","-threads","1","-i",str(src),"-filter_threads","1","-vf",r"select=not(mod(n\,6))","-fps_mode","passthrough","-frames:v",str(n),"-pix_fmt","rgb24","-threads","1","-f","rawvideo","-"]
frames=[]
pix=0
bad=0
with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
    for i,encoded in enumerate(flight["images"]):
        blob=p.stdout.read(1920*1080*3)
        assert len(blob)==1920*1080*3
        im=Image.frombytes('RGB',(1920,1080),blob)
        target=array(encoded)
        assert np.array_equal(sensor(np.asarray(im)),target)
        if 29<=i<45:assert not np.any(target),i
        buf=io.BytesIO()
        im.save(buf,'WEBP',quality=94,method=3)
        data=buf.getvalue()
        with Image.open(io.BytesIO(data)) as test:
            b=int((sensor(np.asarray(test))!=target).sum())
            bad+=b
            pix+=np.count_nonzero(target)
            assert not b,(i,b)
        frames.append('data:image/webp;base64,'+base64.b64encode(data).decode('ascii'))
    assert not p.stdout.read(1) and not p.wait()
with out.open('x',encoding="utf8",newline="\n") as f:
    json.dump(frames,f,separators=(',',':'))
print(out.stat().st_size,len(frames),pix,bad)
