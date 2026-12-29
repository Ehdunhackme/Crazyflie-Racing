"""Check the phone cut against the logged camera pose and each saved crossing forecast."""
from pathlib import Path
import json,hashlib,subprocess
import numpy as np
from PIL import Image
from pulse.audit_video import chase
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def j(p):return json.loads(Path(p).read_text(encoding="utf8"))
run=j('onboard-release.json')
for k,p in [('flight','pulse/demo/pulse.json'),('optics','pulse/optics-demo.json'),('capture','fpv_cut.js'),('sha256','../Onboard.mp4')]:
    assert run[k]==sha(p)
flight=j('pulse/demo/pulse.json')
lens=j('pulse/optics-demo.json')
track=np.asarray(flight["motion"])
n=len(run['rows'])
v,=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json','../Onboard.mp4']))['streams']
assert n==442 and (int(v['nb_frames']),v['width'],v['height'],v['codec_name'],v['pix_fmt'],v['avg_frame_rate'])==(442,1080,1440,'h264','yuv420p','60/1')
def body(t):
    i=min(len(track)-2,int(t*200+1e-6))
    r,s=track[i:i+2]
    u=min(1.,max(0.,(t-r[0])/(s[0]-r[0])))
    q=r[4:8]+u*(s[4:8]-r[4:8])
    w,x,y,z=q/np.linalg.norm(q)
    a=np.array((1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)))
    b=np.array((2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)))
    c=np.array((2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)))
    eye=r[1:4]+u*u*(3.-2*u)*(s[1:4]-r[1:4])+(s[0]-r[0])*u*(1.-u)*((1.-u)*r[8:11]-u*s[8:11])
    return eye,a*np.cos(.19)+c*np.sin(.19),-b,a*np.sin(.19)-c*np.cos(.19)
def error(panel,center,t,lower,gap):
    dy=panel.shape[0]/2.
    f=dy if lower else dy/np.tan(np.deg2rad(55./2.))
    eye,forward,right,down=body(t) if lower else chase(track,t)
    r,g,b=[panel[::2,::2,i] for i in range(3)]
    blue=((r<50)&(g>59)&(g<125)&(b>144))
    if lower and gap:blue=(r>90)&(r<175)&(g>147)&(g<217)&(b>216)
    if lower:blue[-44:,:157]=False
    else:blue[:46,:124]=False
    yy,xx=np.nonzero(blue)
    if not len(xx):return []
    assert center is not None and t<track[-1,0],(t,lower,len(xx))
    center=np.asarray(center)
    x=2*xx+.5;y=2*yy+.5
    rays=forward+(x[:,None]-540)/f*right+(y[:,None]-dy)/f*down
    intersection=eye+rays*((center[0]-eye[0])/rays[:,0])[:,None]
    radius=intersection-center
    d=center+radius*(.75/np.maximum(np.linalg.norm(radius,axis=1),1e-9))[:,None]-eye
    z=d@forward
    return np.hypot(540+f*(d@right)/z-x,dy+f*(d@down)/z-y)
checks=[[],[],[]];count=np.zeros(3,dtype=int)
gaps=0
contact=Image.new("RGB",(328*4,438*2),'white')
pick=[18,168,173,174,222,269,270,390]
command=['ffmpeg','-v','error','-threads','1','-i','../Onboard.mp4','-filter_threads','1','-pix_fmt','rgb24','-threads','1','-f','rawvideo','-']
with subprocess.Popen(command,stdout=subprocess.PIPE) as p:
    for i,(idx,k,hits,top,bot,gap) in enumerate(run["rows"]):
        data=p.stdout.read(1440*1080*3)
        assert len(data)==1440*1080*3
        raw=np.frombuffer(data,dtype=np.uint8).reshape(1440,1080,3)
        t=min(i/60,track[-1,0])
        assert idx==i and k==min(i//6,70) and hits==track[min(int(t*200+1e-6),len(track)-1),15]
        assert gap==(174<=i<270)
        off=raw[630:1358:3,::3,0]
        if gap:
            gaps+=1
            red=off.astype(np.int16)
            orange=(red>122)&(red>raw[630:1358:3,::3,2]+np.int16(45))
            assert np.median(off)<30 and not np.any(orange) and (off>60).mean()<.021,(i,np.max(off),orange.sum(),(off>60).mean())
        else:assert np.median(off)>101,(i,np.median(off))
        if i in pick:
            x=pick.index(i)
            contact.paste(Image.fromarray(raw).resize((324,432),Image.Resampling.LANCZOS),((x%4)*328+2,(x//4)*438+3))
        center=lens["frames"][k]["first"]["center"]
        for lower,panel,show,index in [(False,raw[:624],top,0),(True,raw[630:],bot,1+int(gap))]:
            err=error(panel,center,t,lower,gap)
            if len(err)>8:
                assert show,(i,lower,len(err))
                checks[index].append(err)
                count[index]+=1
    assert not p.stdout.read(1) and not p.wait()
print(n,'frames',gaps,'blank',count,'annotated panels (chase, FPV on, FPV off)')
for k in range(3):
    err=np.concatenate(checks[k]);q=np.quantile(err,[.5,.95,.99])
    print('panel',k,len(err),'pixels; median, p95, p99',q.round(3))
    assert count[k]>20 and q[1]<4. and q[2]<6.
assert gaps==96
contact.save('onboard-encoded.jpg',quality=95)
