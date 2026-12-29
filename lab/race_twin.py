"""Export the measured trajectory as a single visual-only Cyberwave URDF.

It has six coordinates for the Crazyflie and two per hoop. The visual paths
show the completed run, while moving the joints replays it. The replay is
kinematic. No part of this script logs in, controls hardware or calls a service.
"""
import argparse, base64, csv, hashlib, io, json, math, struct, zipfile
import xml.etree.ElementTree as E
from pathlib import Path
import numpy as np

HOME=Path(__file__).resolve().parent
ASSETS=HOME/'assets'
IDENT='aperture_v1'
BODYNAMES=['course_x','course_y','course_z','yaw','pitch','roll']
JOINTS=['ap_'+k for k in BODYNAMES]+[f'ap_ring_{j}_{k}' for j in range(1,9) for k in ('y','z')]
assert len(JOINTS)==22
def fmt(v):return ' '.join(f'{z:.9g}' for z in v)
def angles(q):
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    w,x,y,z=q.T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1.,1.))
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    return np.unwrap(np.stack([yaw,pitch,roll],1),axis=0)

def tape(c):
    r=np.array(c['motion'])
    assert len(r)>0 and r.shape[1]==49 and np.isfinite(r).all()
    assert np.max(np.abs(r[:,0]-np.arange(len(r))*.005))<2e-6
    assert int(r[-1,15])==8 and int(r[-1,16])==1
    rings=r[:,17:].reshape(len(r),8,4)
    assert np.all(rings[:,:,::3]==rings[0,:,::3])
    raw=np.column_stack([r[:,1:4],angles(r[:,4:8]),rings[:,:,1:3].reshape(len(r),16)])
    assert np.max(np.abs(np.diff(raw,axis=0)))<.2
    # A newly inserted asset shows the middle of the camera gap. Playback
    # always sends the first recorded frame before advancing.
    home=20*c['start']+10*c['span']
    return r,raw[home],raw-raw[home],rings[home],home

def stl(triangles,label):
    a=np.asarray(triangles,dtype=np.float32).reshape(-1,3,3)
    assert np.isfinite(a).all()
    n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    keep=np.linalg.norm(n,axis=1)>1e-14
    n=n[keep]
    n/=np.linalg.norm(n,axis=1)[:,None]
    a=a[keep]
    assert len(a)>0
    data=np.zeros(len(a),dtype=[('normal','<f4',(3,)),('p','<f4',(3,3)),('attr','<u2')])
    data['p']=a;data['normal']=n
    return struct.pack('<80sI',('Aperture  '+label).encode(),len(a))+data.tobytes()

def hoop(radius):
    a,b=np.meshgrid(np.arange(80)*2*np.pi/80,np.arange(10)*2*np.pi/10,indexing='ij')
    # The inner surface lies at the physical radius before the scoring margin.
    center=radius+.023
    d=center+.023*np.cos(b)
    x=np.stack([.023*np.sin(b),d*np.cos(a),d*np.sin(a)],2)
    return strip(x,True)
def strip(x,closed=False):
    b=np.roll(x,-1,axis=1)
    y=np.roll(x,-1,axis=0);z=np.roll(b,-1,axis=0)
    if not closed:x,b,y,z=[m[:-1] for m in (x,b,y,z)]
    t=np.stack([np.stack([x,y,z],2),np.stack([x,z,b],2)],0)
    return t.reshape(-1,3,3)
def trail(points,radius=.014):
    v=np.gradient(points,axis=0)
    v/=np.linalg.norm(v,axis=1)[:,None]
    # A parallel-transported frame avoids a discontinuity on steep turns.
    u=np.zeros_like(v)
    last=np.array([0.,0.,1.])
    for i,d in enumerate(v):
        p=last-last.dot(d)*d
        assert np.linalg.norm(p)>.01
        last=u[i]=p/np.linalg.norm(p)
    w=np.cross(u,v)
    angle=np.arange(10)[None,:,None]*2*np.pi/10
    x=points[:,None]+radius*(u[:,None]*np.cos(angle)+w[:,None]*np.sin(angle))
    faces=[strip(x)]
    # Close the two ends for mesh processors that expect solids.
    for a,z in [(x[0],points[0]),(x[-1][::-1],points[-1])]:
        faces.append(np.stack([np.broadcast_to(z,a.shape),a,np.roll(a,-1,axis=0)],1))
    return np.concatenate(faces)

def drone():
    raw=(ASSETS/'cad.js').read_text(encoding='utf8').strip().rstrip(';')
    items=json.loads(raw.split('=',1)[1])
    def mesh(tag):
        a,b=[base64.b64decode(v) for v in items[tag]]
        points=np.frombuffer(a,dtype='<i2').reshape(-1,3)*.000002
        ids=np.frombuffer(b,dtype='<u2').reshape(-1,3)
        return points[ids]
    parts=[]
    for i,(a,b) in enumerate([(1,-1),(1,1),(-1,1),(-1,-1)]):
        theta=.41+.68*i
        x,y=math.cos(theta),math.sin(theta)
        prop=mesh('PropR' if i%2 else 'PropL')
        parts.append(prop@np.array([[x,y,0],[-y,x,0],[0,0,1]])+[a*.0325,b*.0325,.012])
    return {
        'frame':(np.concatenate([mesh(k) for k in ['pcb','battery-holder','motor-holder','connectors']]),'191f24'),
        'cells':(np.concatenate([mesh('battery'),mesh('motors')]),'adb5bb'),
        'contacts':(mesh('connector-pins'),'b69247'),
        'rotors':(np.concatenate(parts),'34434f')}

def export(c,folder):
    r,base,commands,gate,idx=tape(c)
    nodes={}
    obj=E.Element('robot',name=IDENT)
    visual=E.SubElement(obj,'mujoco')
    E.SubElement(visual,'compiler',discardvisual='false',strippath='false',fusestatic='false')
    # Inertials are placeholders for visual links, never used to fly or fit
    # the model. The physics for the racing experiment lives in quad.xml.
    def link(name,mass=.001):
        node=E.SubElement(obj,'link',name=name)
        if name!='base_link':
            inert=E.SubElement(node,'inertial')
            E.SubElement(inert,'origin',xyz='0 0 0',rpy='0 0 0')
            E.SubElement(inert,'mass',value=str(mass))
            E.SubElement(inert,'inertia',ixx='0.00001',ixy='0',ixz='0',iyy='0.00001',iyz='0',izz='0.00001')
        return node
    def add(parent,name,vertices,tint):
        path='meshes/'+name+'.stl'
        assert path not in nodes
        nodes[path]=stl(vertices,name)
        v=E.SubElement(parent,'visual',name=name)
        E.SubElement(E.SubElement(v,'geometry'),'mesh',filename=path)
        rgba=fmt([b/255 for b in bytes.fromhex(tint)]+[1.])
        E.SubElement(E.SubElement(v,'material',name='color_'+name),'color',rgba=rgba)
    def joint(i,parent,child,direction,offset=(0.,0.,0.),rot=(0.,0.,0.)):
        col=commands[:,i];axis=np.eye(3)[direction]
        rev=3<=i<6
        j=E.SubElement(obj,'joint',name=JOINTS[i],type='revolute' if rev else 'prismatic')
        E.SubElement(j,'parent',link=parent.get('name'))
        E.SubElement(j,'child',link=child.get('name'))
        E.SubElement(j,'origin',xyz=fmt(offset),rpy=fmt(rot))
        E.SubElement(j,'axis',xyz=fmt(axis))
        E.SubElement(j,'limit',lower=str(math.floor((col.min()-.01)*100)/100),
                     upper=str(math.ceil((col.max()+.01)*100)/100),velocity='100',effort='1')
    root=link('base_link')
    start=20*c['start'];end=start+20*c['span']
    for label,a,b,tint in [('approach',0,start,'176f88'),('gap',start,end,'fa5b22'),('after',end,len(r)-1,'176f88')]:
        keep=np.unique(np.r_[np.arange(a,b,3),b,start,end])
        keep=keep[(keep>=a)&(keep<=b)]
        add(root,label,trail(r[keep,1:4]),tint)
    p=root
    for i,name in enumerate(BODYNAMES):
        q=link('airframe' if i==5 else 'mount_'+name,.027 if i==5 else .001)
        axis=(0,1,2,2,1,0)[i]
        joint(i,p,q,axis,offset=base[:3] if i==0 else (0.,0.,0.),
              rot=np.eye(3)[axis]*base[i] if i>=3 else (0.,0.,0.))
        p=q
    for label,(triangles,color) in drone().items():add(p,label,triangles,color)
    for j,(x,y,z,radius) in enumerate(gate):
        arm=link(f'slide_{j+1}')
        ring=link(f'ring_{j+1}')
        joint(6+2*j,root,arm,1,(x,y,z))
        joint(7+2*j,arm,ring,2)
        add(ring,f'gate_{j+1}',hoop(radius),'495360')
    E.indent(obj)
    nodes['aperture.urdf']=E.tostring(obj,encoding='utf-8',xml_declaration=True)
    nodes['CRAZYFLOW-LICENSE.txt']=(ASSETS/'CRAZYFLOW-LICENSE.txt').read_bytes()
    folder.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(folder/'race-twin.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(nodes.items()):
            info=zipfile.ZipInfo(name,(2026,12,28,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    with (folder/'joints.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['seconds',*JOINTS])
        for t,row in zip(r[:,0],commands,strict=True):wr.writerow([round(t,4),*row.round(9)])
    info={'source':'MuJoCo 200 Hz','course':c['seed'],'policy':c['policy'],'n':len(r),
          'start':float(r[start,0]),'end':float(r[end,0]),'home':float(r[idx,0]),'finish':float(r[-1,0]),
          'coordinates':'metres and radians, right handed, Z up, +X forward'}
    for file in ('race-twin.zip','joints.csv'):
        info[file]=hashlib.sha256((folder/file).read_bytes()).hexdigest()
    (folder/'replay.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print('Exported',len(commands),'frames,',len(JOINTS),'joints, gap from',info['start'],'to',info['end'])

if __name__=='__main__':
    export(json.loads((HOME/'cases.json').read_text())[0],HOME/'playground')
