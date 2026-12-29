"""Match the saved camera and forecast clock to decoded H.264 frames.

Run at the root of a full extraction with the film in pace.mp4. Requires
ffmpeg, ffprobe and NumPy. A 4 by 4 cell represents one sensor pixel.
"""
import json,subprocess
from pathlib import Path
import numpy as np

COLORS=np.array([[int(x[i:i+2],16) for i in (0,2,4)] for x in
    ('121518','fa5017','00a3ae','f9ae18','296de0','e4383a','1ca666','8e50dc','fb6612')],dtype=np.int16)

def array(codes):
    arr=np.asarray(codes,dtype=int)
    ids=np.repeat(arr%10,arr//10)
    return ids.reshape(84,112)

def sensor(rgb):
    # Average the inner 2x2 samples to leave chroma edges out of the check.
    roi=rgb[40:376,40:488].reshape(84,4,112,4,3)
    centers=roi[:,1:3,:,1:3].mean(axis=(1,3),dtype=np.float32)
    return np.abs(centers[:,:,None,:]-COLORS).sum(axis=-1).argmin(axis=-1)

def blue_mask(rgb):
    # Only the annotation uses this shade of blue in the external view.
    a=rgb[::2,::2]
    mark=(a[:,:,0]<49)&(a[:,:,1]>=63)&(a[:,:,1]<=122)&(a[:,:,2]>149)
    mark[:216,:249]=False
    return mark

def chase(log,t):
    """Recover the eye and three camera axes independently of the renderer."""
    i=min(int(t*200+1.e-6),len(log)-2)
    a,b=log[i:i+2]
    u=np.clip((t-a[0])/(b[0]-a[0]),0.,1.)
    # Position is cubic Hermite. The recorded velocities are interpolated
    # linearly for the camera offset. World z is up.
    v,w=a[8:11],b[8:11]
    pos=a[1:4]+(b[1:4]-a[1:4])*u*u*(3-2*u)+(b[0]-a[0])*u*(1-u)*((1-u)*v-u*w)
    _,y,z=v+(w-v)*u
    eye=pos+np.array([-.32,-.021*y,.092+.007*z])
    aim=pos+np.array([.52,.024*y,-.06+.015*z])
    forward=aim-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    return eye,forward,right,down

def registration(mask,log,time,center):
    """Measure the error of actual blue pixels against the expected rim.

    Back-project pixels onto the gate plane. Normalize the transverse
    coordinates to a circle of radius 0.75 m. Return the reprojection error
    on the 1920 × 1080 image. This check consumes no WebGL matrices.
    """
    eye,forward,right,down=chase(log,time)
    f=540./np.tan(np.deg2rad(55./2.))
    center=np.asarray(center)
    def project(q):
        d=q-eye
        z=d@forward
        return (960.+f*(d@right)/z,540.+f*(d@down)/z,z)
    # Count how much of the contour should be visible, away from the
    # camera inset and edge clipping. Ignore sub-pixel slivers at the edges.
    theta=np.arange(192)*np.pi/96.
    q=center+.75*np.column_stack((np.zeros_like(theta),np.cos(theta),np.sin(theta)))
    x,y,z=project(q)
    inside=((z>.075)&(x>5)&(x<1915)&(y>5)&(y<1075)&((x>503)|(y>438)))
    expected=int(inside.sum()) if center[0]-eye[0]>=.45 else 0
    yy,xx=np.nonzero(mask)
    if not len(xx):return expected,np.zeros(0)
    x=2*xx+.5
    y=2*yy+.5
    rays=forward+(x[:,None]-960.)/f*right+(y[:,None]-540.)/f*down
    points=eye+rays*((center[0]-eye[0])/rays[:,0])[:,None]
    radius=points-center
    scale=.75/np.maximum(1.e-9,np.linalg.norm(radius,axis=1))
    u,v,_=project(center+radius*scale[:,None])
    return expected,np.hypot(x-u,y-v)

def audit(path,flights,trajectory=Path('pulse/demo/pulse.json')):
    source=json.loads(flights.read_text(encoding='utf8'))
    rows=source['frames']
    stop=source['start']+source['span']
    film=json.loads(trajectory.read_text(encoding='utf8'))
    assert (film['seed'],film['policy'])==(source['course'],source['seed'])
    log=np.asarray(film['motion'],dtype=np.float64)
    end=film['motion'][-1][0]
    assert [f['camera'] for f in rows]==film['images']
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-show_streams',str(path)]))
    v,=info['streams']
    assert (v['width'],v['height'],v['avg_frame_rate'])==(1920,1080,'60/1')
    n=int(v['nb_frames'])
    assert n==round((end+.35)*60)
    assert len(rows)==len(film['commands'])
    truth=[array(f['camera']) for f in rows]
    command=['ffmpeg','-loglevel','error','-threads','1','-i',str(path),
        '-pix_fmt','rgb24','-threads','1','-f','rawvideo','-']
    frames=gap=ring=both=wrong=unlit=0
    targets=0
    dark=[]
    projected=[]
    clear=0
    with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
        for j in range(n):
            blob=proc.stdout.read(1920*1080*3)
            assert len(blob)==1920*1080*3,j
            frame=np.frombuffer(blob,dtype=np.uint8).reshape(1080,1920,3)
            k=min(j//6,len(rows)-1)
            expected=truth[k]
            observed=sensor(frame)
            pixels=int(np.count_nonzero(expected))
            mismatch=int(np.count_nonzero(expected!=observed))
            wrong+=mismatch
            targets+=pixels
            assert mismatch<=max(6,.035*pixels),(j,k,mismatch,pixels)
            isgap=source['start']<=k<stop
            if isgap:
                gap+=1
                assert not np.any(observed),j
            mask=blue_mask(frame)
            dots=int(mask.sum())
            ready=rows[k]['first']['center'] is not None and j<end*60
            if ready:
                count,errors=registration(mask,log,j/60.,rows[k]['first']['center'])
                if count>=24:
                    assert dots>=15,(j,dots,count)
                    clear+=1
                if dots>=15:projected.append(errors)
            if dots>=15:
                assert ready,(j,k,dots)
                ring+=1
                both+=int(isgap)
            elif ready:
                unlit+=1
                dark.append(j)
            frames+=1
        assert not proc.stdout.read(1)
        assert proc.wait()==0
    assert frames==n and gap==96 and both>0 and ring>0 and targets>0
    distances=np.concatenate(projected)
    med,q95,q99=np.quantile(distances,[.5,.95,.99])
    print('Blue pixels checked',len(distances),'clear frames',clear,'registration error',
        np.round([med,q95,q99],3),'px at median, p95, p99.')
    assert clear>0 and q95<5. and q99<8.
    print(frames,'frames',gap,'during outage,',ring,'visible projections,',both,'in outage.')
    print(wrong,'different labels after compression,',targets,'foreground pixels,',
          unlit,'frames with a crossing but no visible rim.')
    print('First frames with a hidden rim',dark[:12])

if __name__=='__main__':
    audit(Path('pace.mp4'),Path('pulse/optics-demo.json'))
