"""Render the selected confirmation flight directly from its simulated poses.

No text, retiming or fitted poses. Reuse the camera and motor phase integrator
from the first film. A fresh temporary working directory isolates all outputs.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import render

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'bounded'

def read(path):
    with path.open(encoding='utf8') as f:return json.load(f)

def selected():
    e=read(B/'example.json')
    name=e['primary']
    assert name==read(B/'confirmation.json')['main']
    clip=read(B/'demo'/f'{name}.json')
    trial=e['records'][name]
    path=B/'races'/f"{name}-{e['seed']}.csv"
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert digest==read(path.with_suffix('.json'))['digest']
    with path.open(encoding='utf8',newline='') as f:
        assert sum(row==trial for row in csv.DictReader(f))==1
    assert int(trial['result'])==1 and int(trial['gates'])==8
    assert clip['controller']==trial['mode'] and clip['policy']==int(trial['seed'])
    assert clip['seed']==int(trial['course']) and clip['start']==int(trial['start'])
    assert clip['span']==int(trial['gap']) and clip['speed']==float(trial['speed'])
    assert abs(clip['motion'][-1][0]-float(trial['time']))<1.e-6
    return clip

def preflight(clip):
    poses=clip['motion']
    assert len(poses)>200 and all(len(p)==49 for p in poses)
    assert all(abs(t[0]-.005*i)<1.e-7 and all(math.isfinite(v) for v in t) for i,t in enumerate(poses))
    assert clip['rows'][-1][0]==poses[-1][0] and poses[-1][15]==8
    assert len(clip['crossings'])==8 and all(d[0]>0 and d[4]>=0 for d in clip['crossings'])
    print(clip['controller'],len(poses),'poses,',poses[-1][0],'s',flush=True)

def validate(f,clip):
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-print_format','json','-show_streams',str(f)]))
    video,=data['streams']
    assert (video['width'],video['height'],video['avg_frame_rate'])==(1920,1080,'60/1')
    assert (video['codec_name'],video['pix_fmt'])==('h264','yuv420p')
    assert (video['color_space'],video['color_range'])==('bt709','tv')
    assert int(video['nb_frames'])==round(60*(clip['motion'][-1][0]+.35))
    raw=f.read_bytes()
    assert raw.index(b'moov')<raw.index(b'mdat')
    print(video['nb_frames'],'frames,',len(raw),'bytes,',hashlib.sha256(raw).hexdigest()[:16])

def make(clip,proof,*,prefix='paired',stills='angle'):
    if not (prefix.isalnum() and stills.isalnum()):raise ValueError('invalid filename')
    preflight(clip)
    copies=({f'check{i}.jpg':f'{stills}-{i}.jpg' for i in range(3)} if proof else
            {'flight.mp4':prefix+'.mp4','flight.webp':prefix+'.webp','social.jpg':prefix+'-social.jpg'})
    for dest in copies.values():
        target=ROOT/dest
        if target.is_symlink() or target.exists():
            raise FileExistsError(f'Keep existing output safe by rendering from a fresh directory. Found {dest}')
    old=Path.cwd()
    with tempfile.TemporaryDirectory(prefix='race-film-') as folder:
        temp=Path(folder)
        (temp/'assets').mkdir()
        for name in ('movie.js','assets/gray.js','assets/three.min.js','assets/cad.js'):
            shutil.copyfile(ROOT/name,temp/name)
        # No forecast layer on the camera. The clean scene needs only
        # positions, orientations, angular velocities and the gate poses.
        original=render.scene
        try:
            os.chdir(temp)
            render.cases=[clip]
            render.scene=lambda: render.read('assets/gray.js')
            render.movie(proof)
            if not proof:validate(temp/'flight.mp4',clip)
            for src,dest in copies.items():
                with (temp/src).open('rb') as a,(ROOT/dest).open('xb') as b:shutil.copyfileobj(a,b)
        finally:
            os.chdir(old)
            render.scene=original

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--proof',action='store_true',help='Save only three stills')
    p.add_argument('--check',action='store_true',help='Verify a finished film')
    args=p.parse_args()
    flight=selected()
    if args.check:
        preflight(flight)
        validate(ROOT/'paired.mp4',flight)
    else:make(flight,args.proof)
