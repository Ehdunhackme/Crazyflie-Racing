"""Optional 3D joint replay for the custom Cyberwave Playground twin.

No service or SDK is accessed unless --playground-twin is explicitly given.
There is no live, billable cloud-simulation or hardware playback mode.
"""
from pathlib import Path
from uuid import UUID
import csv,hashlib,math,time,json,argparse
from importlib.metadata import version
HOME=Path(__file__).resolve().parent
LABELS=('ap_course_x','ap_course_y','ap_course_z','ap_yaw','ap_pitch','ap_roll')+tuple(
    f'ap_ring_{i}_{d}' for i in range(1,9) for d in ('y','z'))

def load(folder):
    info=json.loads((folder/'replay.json').read_text())
    for f in ('race-twin.zip','joints.csv'):
        if hashlib.sha256((folder/f).read_bytes()).hexdigest()!=info[f]:
            raise ValueError(f+' does not match the recorded flight')
    with open(folder/'joints.csv',newline='') as f:
        r=csv.reader(f)
        if next(r)!=['seconds',*LABELS]:raise ValueError('Unexpected channel order')
        frames=[]
        for i,row in enumerate(r):
            t,*values=map(float,row)
            if abs(i/200-t)>1e-6 or not math.isfinite(t):raise ValueError('Invalid timestamp')
            if not all(math.isfinite(v) and abs(v)<60 for v in values):raise ValueError('Invalid position')
            frames.append((t,dict(zip(LABELS,values,strict=True))))
    if len(frames)!=info['n'] or not 2<len(frames)<=4001:raise ValueError('Invalid frame count')
    return info,frames

def thin(data,hz):
    for row in data[:-1:200//hz]:yield row
    yield data[-1]

def play(client,identifier,data,rate=1.,now=time.monotonic,wait=time.sleep):
    # Resolve one existing visual asset, then use the lightweight browser
    # profile. Send one absolute map per tick, never one request per joint.
    twin=client.twin(twin_id=str(UUID(identifier)))
    client.affect('playground')
    def check():
        config=client.config
        if config.runtime_mode!='simulation' or config.source_type!='sim':
            raise RuntimeError('Expected the Playground simulation channel')
    check()
    if set(twin.joints.list())!=set(LABELS):
        raise ValueError('Choose the custom 22-joint race twin from race-twin.zip')
    if str(twin.uuid)!=str(UUID(identifier)):raise ValueError('Twin ID mismatch')
    def send(frame):
        check()
        twin.joints.set(frame[1],source_type='sim_tele',mode='absolute',degrees=False)
    send(data[0])
    wait(.4)
    start=now()
    sent=1
    for i,(stamp,_) in enumerate(data[1:],1):
        remaining=stamp/rate-(now()-start)
        if remaining>0:wait(remaining)
        # Skip stale intermediate poses when delivery is slower than playback.
        if i+1<len(data) and now()-start>data[i+1][0]/rate:continue
        send(data[i]);sent+=1
    return sent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--playground-twin',help='UUID of the isolated race twin in the browser Playground')
    p.add_argument('--rate',choices=[.25,.5,1.],type=float,default=.5)
    p.add_argument('--hz',choices=[10,20,25],type=int,default=20)
    args=p.parse_args()
    folder=HOME if (HOME/'joints.csv').exists() else HOME/'playground'
    info,frames=load(folder)
    sequence=list(thin(frames,args.hz))
    print('Course',info['course'],'seed',info['policy'],len(frames),'frames,',info['finish'],'s.')
    if not args.playground_twin:
        print('Local file check passed. No connection opened.')
        return
    if version('cyberwave')!='0.7.8':raise RuntimeError('This replay adapter targets cyberwave==0.7.8')
    from cyberwave import Cyberwave
    with Cyberwave() as cw:
        n=play(cw,args.playground_twin,sequence,args.rate)
        print('Sent',n,'of',len(sequence),'poses to the Playground channel.')

if __name__=='__main__':main()
