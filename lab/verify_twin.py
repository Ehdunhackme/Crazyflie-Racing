"""Check the zipped URDF against the recorded poses, never the site render."""
from pathlib import Path
import tempfile,xml.etree.ElementTree as E,csv,hashlib,io,json,sys,zipfile,struct
import numpy as np
from race_twin import HOME,JOINTS,IDENT

def inputs(c,folder):
    meta=json.loads((folder/'replay.json').read_text())
    for name in ['joints.csv','race-twin.zip']:
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==meta[name]
    assert meta['course']==c['seed'] and meta['policy']==c['policy']
    assert meta['start']==c['start']/10 and meta['end']==(c['start']+c['span'])/10
    r=np.array(c['motion'])
    assert len(r)==meta['n'] and meta['finish']==r[-1,0]
    with open(folder/'joints.csv') as stream:
        assert next(csv.reader(stream))==['seconds',*JOINTS]
        arr=np.loadtxt(stream,delimiter=',')
    assert arr.shape==(len(r),23) and np.max(np.abs(r[:,0]-arr[:,0]))<1.e-7
    assert np.isfinite(arr).all() and np.max(abs(arr[round(meta['home']*200),1:]))<1.e-8
    with zipfile.ZipFile(folder/'race-twin.zip') as z:
        assert z.testzip() is None
        assert len(set(z.namelist()))==len(z.namelist())
        xml=E.fromstring(z.read('aperture.urdf'))
        assert xml.get('name')==IDENT
        assert not xml.findall('.//collision')
        valid={'aperture.urdf','CRAZYFLOW-LICENSE.txt'}
        for m in xml.findall('.//mesh'):
            name=m.get('filename');valid.add(name)
            assert name.startswith('meshes/') and len(name.split('/'))==2
            assert name.endswith('.stl') and '\\' not in name and ':' not in name
            blob=z.read(name)
            assert len(blob)==84+50*struct.unpack_from('<I',blob,80)[0]
        assert valid==set(z.namelist())
        joints=xml.findall('joint')
        assert [t.get('name') for t in joints]==JOINTS
        for i,j in enumerate(joints):
            limit=j.find('limit')
            assert float(limit.get('lower'))<arr[:,i+1].min()
            assert float(limit.get('upper'))>arr[:,i+1].max()
            assert (abs(np.diff(arr[:,i+1])*200)<float(limit.get('velocity'))).all()
    return r,arr

def verify(c,folder,kinematics=True):
    r,arr=inputs(c,folder)
    if not kinematics:
        print('Validated URDF, motion, course ID, 22 joint ranges and package hashes')
        return
    import mujoco as mj
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(folder/'race-twin.zip') as z:z.extractall(tmp)
        model=mj.MjModel.from_xml_path(str(Path(tmp)/'aperture.urdf'))
        print('Loaded URDF in MuJoCo',mj.__version__,model.njnt,'joints,',model.ngeom,'visuals')
        assert model.njnt==22 and model.ngeom==15
        data=mj.MjData(model)
        ids=[model.body('airframe').id]+[model.body(f'ring_{j+1}').id for j in range(8)]
        index=[model.joint(s).qposadr[0] for s in JOINTS]
        actual=[]
        for row in arr:
            data.qpos[index]=row[1:]
            mj.mj_kinematics(model,data)
            actual.append(np.r_[data.xpos[ids].ravel(),data.xquat[ids[0]]])
        actual=np.asarray(actual)
        xyz=np.column_stack([r[:,1:4],r[:,17:].reshape(len(r),8,4)[:,:,:3].reshape(len(r),24)])
        delta=np.linalg.norm((xyz-actual[:,:27]).reshape(-1,3),axis=1)
        quat=r[:,4:8].copy()
        quat/=np.linalg.norm(quat,axis=1,keepdims=True)
        generated=actual[:,27:]
        dist=np.minimum(np.linalg.norm(quat-generated,axis=-1),np.linalg.norm(quat+generated,axis=-1))
        print(len(arr),'frames. Max position error',delta.max(),'m. Max quaternion difference',dist.max())
        assert delta.max()<1e-6 and dist.max()<1.e-6

if __name__=='__main__':
    if '--dev' in sys.argv:
        out=HOME/'dev-twin'
        sample=json.loads((out/'example.json').read_text())
    else:
        sample=json.loads((HOME/'cases.json').read_text())[0];out=HOME/'playground'
    verify(sample,out,'--files' not in sys.argv)
