"""Phone edit from the fixed race log. No new controller calls or camera feedback."""
from pathlib import Path
import sys,json,hashlib,subprocess,io,base64,time,os
from PIL import Image
from playwright.sync_api import sync_playwright
from pulse.scene import renderer, series
ROOT=Path(__file__).resolve().parent
def j(p):return json.loads((ROOT/p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def prep():
    clip=j("pulse/demo/pulse.json")
    lens=j("pulse/optics-demo.json")
    example=j("pulse/demo/example.json")
    assert lens["replay"]==sha("pulse/demo/pulse.json")
    assert lens["test"]==sha("pulse/test.json")
    assert example["primary"]=="pulse" and int(example["course"])==clip["seed"] and int(example["seed"])==clip["policy"]
    assert (clip["span"],clip["start"],clip["motion"][-1][0])==(16,29,7.025)
    assert (len(clip["motion"]),len(clip["images"]))==(1406,71)
    assert example["rank"]==5117 and example["candidates"]==10233
    assert "F=42." in (ROOT/"camera.h").read_text()
    return dict(clip,prediction=series(clip,'demo'))
def main(proof):
    note=prep()
    duration=round((note["motion"][-1][0]+.35)*60)
    assert duration==442
    dest=ROOT/"onboard.mp4"
    if not proof:assert not dest.exists() and not (ROOT/"onboard.json").exists()
    with sync_playwright() as pw:
        b=pw.chromium.launch(args=["--use-angle=swiftshader","--disable-background-networking","--disable-extensions","--renderer-process-limit=1"])
        try:
            page=b.new_page()
            page.route("**/*",lambda route:route.abort())
            page.on("pageerror",lambda e:print("Render error",str(e)[:147],flush=True))
            for p in ['assets/three.min.js','assets/cad.js']:
                page.add_script_tag(path=str(ROOT/p))
            page.add_script_tag(content=renderer())
            page.evaluate('()=>Hall.ready')
            ink=(ROOT/'pulse/ring.js').read_text(encoding="utf8")
            assert ink.count("origin=0)")==ink.count("ctx.strokeStyle='#095cca'")==1
            ink=ink.replace("origin=0)","origin=0,dark=false)").replace("ctx.strokeStyle='#095cca'","ctx.strokeStyle=dark?'#8cc5ff':'#095cca'")
            ink=ink.replace("ctx.strokeStyle='rgba(251,254,255,.9)'","ctx.strokeStyle=dark?'#111a24':'rgba(251,254,255,.9)'")
            page.add_script_tag(content=ink+'\n'+(ROOT/'fpv_cut.js').read_text(encoding="utf8"))
            page.evaluate('v=>{window.drawCut=vertical(v)}',note)
            def get(i):
                row,data=page.evaluate("i=>drawCut(i)",i)
                assert row[0]==i and row[1]==min(i//6,70)
                assert row[5]==(174<=i<270)
                assert (not row[3] and not row[4]) or note["prediction"][row[1]]
                return row,base64.b64decode(data)
            start=time.monotonic()
            if proof:
                board=Image.new('RGB',(3*348,3*464),(255,255,255))
                for k,i in enumerate([18,48,97,142,168,179,222,278,390]):
                    row,blob=get(i)
                    print(row,flush=True)
                    im=Image.open(io.BytesIO(blob)).convert("RGB")
                    assert im.size==(1080,1440)
                    board.paste(im.resize((342,456),Image.Resampling.LANCZOS),((k%3)*348+3,(k//3)*464+4))
                board.save(ROOT/'onboard-proof.jpg',quality=96)
                print("9 samples took",time.monotonic()-start,"seconds",flush=True)
                return
            command=["ffmpeg","-v","error","-n","-f","image2pipe","-framerate","60","-c:v","mjpeg","-threads","1","-i","-",
                     "-filter_threads","1","-vf","scale=in_range=full:out_range=limited:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p",
                     "-color_range","tv","-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709","-an","-map_metadata","-1",
                     "-c:v","libx264","-threads","1","-pix_fmt","yuv420p","-preset","fast","-crf","15","-maxrate","13M","-bufsize","17M","-g","30",
                     "-movflags","+faststart",str(dest)]
            rows=[]
            with subprocess.Popen(command,stdin=subprocess.PIPE) as enc:
                for i in range(duration):
                    row,blob=get(i)
                    rows.append(row)
                    enc.stdin.write(blob)
                    if i%60==0:print("frame",i,round(time.monotonic()-start,1),flush=True)
                enc.stdin.close()
                assert enc.wait()==0
            with (ROOT/'onboard.json').open('x',encoding="utf8",newline="\n") as f:
                json.dump(dict(sha256=sha(dest),flight=sha('pulse/demo/pulse.json'),optics=sha("pulse/optics-demo.json"),
                    capture=sha("fpv_cut.js"),rows=rows),f,separators=(',',':'))
                f.write("\n")
            print(len(rows),dest.stat().st_size,sha(dest)[:16])
        finally:b.close()
if __name__=='__main__':
    assert sys.argv[1:] in (['--proof'],['--encode'])
    main(sys.argv[1]=='--proof')
