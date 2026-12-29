"""One supplemental training clip. Real time in the actual test film."""
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
import argparse,base64,hashlib,io,json,math,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'pulse'
FPS=60
SLOW=3
HOLD=52

def load():
    def read(name):return json.loads((P/'example'/(name+'.json')).read_text(encoding='utf8'))
    pair=[read('stay'),read('change')]
    doc=read('case')
    split=doc['tick']/10
    gate=doc['runs']['stay']['decision']['passed']
    assert gate==5 and split==5.1 and doc['value']>0
    assert [c['motion'][-1][15:17] for c in pair]==[[gate,3],[8,1]]
    assert pair[0]['motion'][:doc['tick']*20+1]==pair[1]['motion'][:doc['tick']*20+1]
    assert pair[0]['crossings'][gate][4]<0<pair[1]['crossings'][gate][4]
    a,b=[c['motion'] for c in pair]
    assert len(a)<len(b) and all(i[17:]==j[17:] for i,j in zip(a,b))
    assert all(len(p)==49 and abs(p[0]-.005*j)<1.e-7 for r in (a,b) for j,p in enumerate(r))
    assert [c['seed'] for c in pair]==[doc['course']]*2
    start=split-.8
    end=a[-1][0]
    n=math.ceil((end-start)*SLOW*FPS)+HOLD
    return pair,split,start,end,n

def verify(path):
    pair,split,start,end,n=load()
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-print_format','json','-show_streams',str(path)]))
    video,=d['streams']
    assert int(video['nb_frames'])==n
    assert video['codec_name']=='h264' and video['pix_fmt']=='yuv420p'
    assert (video['width'],video['height'],video['avg_frame_rate'])==(1920,1080,'60/1')
    assert video['color_space']=='bt709' and video['color_range']=='tv'
    buf=path.read_bytes()
    assert buf.index(b'moov')<buf.index(b'mdat')
    print(n,'frames',round(n/FPS,3),'s',len(buf),'bytes',hashlib.sha256(buf).hexdigest()[:16])

def movie(proof,dest):
    pair,split,start,end,n=load()
    if not proof:
        assert not dest.exists() and not dest.is_symlink() and dest.suffix=='.mp4'
    with sync_playwright() as pw:
        graphics=(['--use-angle=d3d11','--enable-gpu','--ignore-gpu-blocklist'] if sys.platform=='win32'
                  else ['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        browser=pw.chromium.launch(args=graphics)
        try:
            tab=browser.new_page()
            for source in ('assets/three.min.js','assets/cad.js','assets/gray.js','pulse/decision_movie.js'):
                tab.add_script_tag(path=str(ROOT/source))
            tab.evaluate('()=>Hall.ready')
            tab.evaluate('([c,s])=>{window.frame=atGate(c,s)}',[pair,split])
            def frame(t):
                return base64.b64decode(tab.evaluate('t=>frame(t)',t))
            if proof:
                box=Image.new('RGB',(3*560,3*315))
                for j,t in enumerate((4.4,5.0,5.2,5.38,5.56,5.74,5.966,6.13,end)):
                    snap=Image.open(io.BytesIO(frame(t))).convert('RGB')
                    assert snap.size==(1920,1080)
                    box.paste(snap.resize((560,315),Image.Resampling.LANCZOS),(j%3*560,j//3*315))
                assert dest.suffix=='.jpg'
                with dest.open('xb') as f:box.save(f,format='JPEG',quality=95)
                print(dest.name,n,'planned frames')
                return
            colors=['-vf','scale=in_range=full:out_range=limited:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p',
                    '-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709']
            cmd=['ffmpeg','-loglevel','error','-n','-f','image2pipe','-c:v','mjpeg','-framerate',str(FPS),
                 '-threads','1','-i','-',*colors,'-c:v','libx264','-threads','2','-pix_fmt','yuv420p',
                 '-preset','fast','-crf','16','-maxrate','12M','-bufsize','15M','-movflags','+faststart',str(dest)]
            process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
            try:
                last=None
                for i in range(n):
                    t=start+i/(FPS*SLOW)
                    if t<end:encoded=frame(t)
                    else:
                        if last is None:last=frame(end)
                        encoded=last
                    process.stdin.write(encoded)
                    if i%100==0:print(i,n,flush=True)
            finally:
                process.stdin.close()
                code=process.wait()
            assert code==0
            verify(dest)
        finally:browser.close()

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--proof',action='store_true')
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    output=args.out or Path('proof-branch.jpg' if args.proof else 'decision.mp4')
    if args.verify:verify(output)
    else:movie(args.proof,output)
