"""Build the standalone replay and a synchronized 60fps film from saved model outputs."""
import json,sys,subprocess,base64,io
from pathlib import Path
def read(s):return Path(s).read_text(encoding='utf8')
def scene():
    js=read('assets/gray.js')
    return js.replace('  function paint(clip',read('forecast.js')+'\n  function paint(clip').replace('    renderer.render(scene,cam)','    predict(clip,t,r)\n    renderer.render(scene,cam)').replace('return clip.tracking[i]','return clip.est[i]')
def viewer(cases,held,waiting,output='replay.html',*,custom=False):
    s=read('assets/view.htm')
    missed={'refined':'Joint + plan','firstplan':'v1','staticpos':'Frozen estimate'}[cases[-1]['controller']]
    s=s.replace('Crazyflie flight test','Racing through a camera blackout')
    s=s.replace('<link rel="stylesheet" href="hall.css">','<style>'+read('assets/hall.css')+'#jump,#compare{width:100%;margin-top:10px}#compare[aria-pressed=true]{background:#272e30;color:white}#compare[hidden]{display:none}#compare:focus-visible{outline:3px solid #3478aa}#status{font-size:14px}#which{font-size:14px;margin:0;min-height:20px}#sensor{width:145px;max-width:100%}#forecast{accent-color:#006a9e}h2{line-height:1.3} </style>')
    options=enumerate(("2.0 m/s","1.5 m/s","1.0 m/s","Original speeds",
                       f"{missed} miss · {cases[-1]['span']/10:.1f} s gap","Recovery · 4.0 s gap"))
    note=f"The first flight loses sight of the gates at {cases[0]['start']*.1:.1f} s. Pause it and switch between the prediction and the last sighting. You can do the same in the four-second gap to see what changes when the drone waits for another frame."
    order="The first four flights have the same initial state and policy."
    select="The recovery example is the median miss distance among cases that finished after braking for an unseen gate."
    if custom:
        c=cases[0]
        options=[(0,'Predict or hold'),(5,'Recover or continue')]
        note=(f"Layout {c['seed']-1970000000}, seed {c['policy']}. The gates move at up to {c['speed']:g} m/s. "
              f"The mask goes blank for {c['span']*.1:.1f} s at {c['start']*.1:.1f} s. Switch controllers at any time.")
        order="All three flights have the same initial state and dropout schedule."
        select="The recovery comparison runs the same controller with an additional braking rule. Sometimes it never needs to intervene."
    s=s[:s.index('<div class="tabs">')]+'''<label for="record">Flight</label><select id="record">'''+''.join(
        f'<option value="{i}">{label}</option>' for i,label in options)+'''</select>
    <button id="jump">Replay the gap</button>
    <button id="compare" aria-pressed="false" aria-describedby="which">Hold the last gate estimate</button>
    <p id="which" aria-live="polite">Predicting gate motion during the gap.</p>
    <label><input type="checkbox" id="forecast" checked> Show predictions</label>
    <p>The dots show one second of predicted flight. A dashed ring marks the estimated opening.</p>'''+s[s.index('<label for="angle">'):]
    s=s[:s.index('<section>')]+f'''<section><div><h2>Fly the same race twice</h2>
    <p>{note}</p></div>
    <div><h2>What goes missing?</h2><p>The chase camera shows the whole scene. The drone only sees the colored masks in Sensor pixels and still receives its own flight state during the gap. Every run also drops individual frames at random with probability 0.12.</p></div></section></main>
    <dialog><button id="close">Close</button><h2>Simulation notes</h2>
    <p><span id="caseInfo"></span> The speeds refer to the lateral motion of the gates. {order} The last-estimate comparison holds the internal gate centers fixed and clears the predicted velocity and oscillation for the forced gap. The gates keep moving. {select} This simulation adapts DiffDreamer. The policy commands tilt and vertical acceleration at 10 Hz. MuJoCo advances motor and rigid-body dynamics at 200 Hz. Only the saved results are replayed here.</p>
    <p>I predict from the current state and the actual first action. The remaining nine steps use the actor with its fitted gains. A new observation or correction can change the flight. Predictions restart every 100 ms. Chase and onboard video show the rendered world. Neither is the model input.</p></dialog>'''
    def pack(items):
        # Keep high-rate motion, masks and interactive telemetry. Full training
        # diagnostics are available separately in the archive.
        mode=lambda c:{k:v for k,v in c.items() if k not in ('attempts','crossings')}
        return json.dumps(list(map(mode,items)),separators=(',',':'))
    clips='const CASES='+pack(cases)+';const HELD='+pack([held])+'[0];const WAITING='+pack(waiting)+';'
    parts=['/* '+read('assets/THREE-LICENSE.txt')+' */\n'+read('assets/three.min.js'),'/* '+read('assets/CRAZYFLOW-LICENSE.txt')+' */\n'+read('assets/cad.js'),scene(),clips,read('viewer.js')]
    s+=''.join('<script>\n'+part+'\n</script>' for part in parts)+'</body></html>'
    Path(output).write_text(s,encoding='utf8')
def movie(proof,compare=False):
    from PIL import Image
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        graphics=['--enable-gpu','--use-angle=d3d11','--ignore-gpu-blocklist'] if sys.platform=='win32' else ['--use-angle=swiftshader','--enable-unsafe-swiftshader']
        b=pw.chromium.launch(args=graphics)
        p=b.new_page()
        for js in ['three.min.js','cad.js']:p.add_script_tag(path=str(Path('assets',js).resolve()))
        p.add_script_tag(content=scene());p.evaluate('()=>Hall.ready')
        if compare:
            clips=json.loads(read('waiting.json'))
            p.add_script_tag(path=str(Path('paired_movie.js').resolve()))
            p.evaluate('c=>{window.paint=pairedMovie(c)}',clips)
            trigger=clips[1]['waiting'].index(1)*.1
            start=max(0.,trigger-1.15)
            duration=clips[1]['motion'][-1][0]-start+.42
            target='recovery.mp4'
        else:
            p.add_script_tag(path=str(Path('movie.js').resolve()))
            p.evaluate('c=>{window.paint=movie(c)}',cases[0])
            start=0.;duration=cases[0]['motion'][-1][0]+.35
            target='flight.mp4'
        def image(t):return base64.b64decode(p.evaluate('t=>paint(t)',t))
        t0=cases[0]['start']*.1
        if proof:
            stills=[start+.15,trigger+.62,clips[0]['motion'][-1][0]+.12,duration+start-.2] if compare else [.8,t0+.4,t0+1.45]
            for i,t in enumerate(stills):
                im=Image.open(io.BytesIO(image(t)))
                im.thumbnail((768,432));im.save(('side' if compare else 'check')+str(i)+'.jpg',quality=92)
        else:
            # Canvas produces full-range JPEG with a 601 matrix. Explicitly
            # convert to limited-range HD video for browser and phone players.
            colors=['-vf','scale=in_range=full:out_range=limited:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p',
                    '-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709']
            cmd=['ffmpeg','-loglevel','error','-y','-f','image2pipe','-c:v','mjpeg','-framerate','60','-threads','2','-i','-',*colors,'-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-preset','fast','-crf','16','-maxrate','14M','-bufsize','17M','-movflags','+faststart',target]
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
            for i in range(round(duration*60)):
                frame=image(start+i/60)
                if compare and i==int(min(duration-.25,trigger-start+.94)*60):
                    Image.open(io.BytesIO(frame)).save('recovery.webp',quality=94)
                if not compare and i==round((cases[0]['crossings'][6][0]-.55)*60):
                    pic=Image.open(io.BytesIO(frame));pic.save('flight.webp',quality=94)
                    from PIL import ImageOps
                    ImageOps.fit(pic,(1200,630)).save('social.jpg',quality=92)
                proc.stdin.write(frame)
            proc.stdin.close();assert proc.wait()==0
        b.close()
if __name__=='__main__':
    cases=json.loads(read('cases.json'))
    viewer(cases,json.loads(read('held.json')),json.loads(read('waiting.json')))
    if '--html' not in sys.argv:
        if '--pair' not in sys.argv:movie('--proof' in sys.argv)
        if '--pair' in sys.argv or '--both' in sys.argv:movie('--proof' in sys.argv,True)
