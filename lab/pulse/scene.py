"""Add the same logged forecast to the hero video and the side-by-side replay."""
import json,hashlib,os,shutil,tempfile
from pathlib import Path
from .lock import DIR,h

ROOT=Path(__file__).resolve().parents[1]

def text(p):
    return (ROOT/p).read_text(encoding="utf8")

def sub(s,needle,replacement):
    assert s.count(needle)==1,needle
    return s.replace(needle,replacement)

def renderer():
    return sub(text('assets/gray.js'),'return {paint,change,renderer,light}',
               'return {paint,change,renderer,light,projection:cam}')

def read(clip,folder):
    fixture=folder=='fixture'
    target='optics-development.json' if fixture else f'pulse/optics-{folder}.json'
    d=json.loads(text(target))
    if not fixture:
        assert d['replay']==h(DIR/folder/'pulse.json')
        assert d['test']==h(DIR/'test.json')
    assert (d['course'],d['seed'])==(clip['seed'],clip['policy'])
    assert (d['start'],d['span'])==(clip['start'],clip['span'])
    assert d['radius']==.75 and d['clock']==.1
    assert len(d['frames'])==len(clip['images'])==len(clip['commands'])
    for i,(frame,image,u) in enumerate(zip(d['frames'],clip['images'],clip['commands'],strict=True)):
        assert frame['camera']==image and frame['tick']==i
        assert all(abs(a-b)<1.e-6 for a,b in zip(frame['applied'],u,strict=True))
        if d['start']<=i<d['start']+d['span']:assert image==[94080]
        assert len(frame['forecast'])==18
        for k in ('first','second'):
            row=frame[k]
            assert (row['center'] is None)==(row['eta'] is None)
            if row['center'] is not None:assert row['seen'] and 0<row['eta']<=1.701
    return d

def series(clip,folder):
    d=read(clip,folder)
    return [r['first']['center'] for r in d['frames']]

def film(clip,proof=False,fixture=False):
    import render
    from bounded.film import preflight,validate
    folder='fixture' if fixture else 'demo'
    preflight(clip)
    prefix='draft' if fixture else 'pulse'
    target='pace'
    output=({f'check{i}.jpg':f'{prefix}-{i}.jpg' for i in range(3)} if proof else
            {'flight.mp4':target+'.mp4','flight.webp':target+'.webp','social.jpg':target+'-social.jpg'})
    assert proof or not fixture
    for dest in output.values():
        if (ROOT/dest).exists() or (ROOT/dest).is_symlink():raise FileExistsError(dest)
    scene=dict(clip,prediction=series(clip,folder))
    with tempfile.TemporaryDirectory(prefix='optics-film-') as folder:
        subdir=Path(folder)
        (subdir/'assets').mkdir()
        for asset in ('assets/three.min.js','assets/cad.js'):
            shutil.copyfile(ROOT/asset,subdir/asset)
        script=text('pulse/ring.js')+'\n'+text('pulse/pace_movie.js')
        (subdir/'movie.js').write_text(script,encoding='utf8')
        saved=render.scene
        prev=os.getcwd()
        try:
            os.chdir(subdir)
            render.cases=[scene]
            render.scene=renderer
            render.movie(proof)
            if not proof:validate(subdir/'flight.mp4',clip)
            for src,dest in output.items():
                with (subdir/src).open('rb') as a,(ROOT/dest).open('xb') as b:shutil.copyfileobj(a,b)
        finally:
            render.scene=saved
            os.chdir(prev)

def decorate(data,pred):
    # The base packed stream stays byte-identical. Only the nominated
    # joint actor has a forecast in this file.
    data=sub(data,text('assets/gray.js'),renderer())
    ui='<label class="rim"><input id="predicted" type="checkbox" checked>Show the joint pilot’s prediction</label>'
    style='.rim{display:flex;align-items:center;gap:7px;font-size:14px;line-height:1.4;padding:8px 0;cursor:pointer}.rim input{accent-color:#095cca;width:16px;height:16px;margin:0;flex:0 0 auto}.rim:has(input:disabled){color:#616a71;cursor:default}'
    data=sub(data,'</style>',style+'</style>')
    data=sub(data,'<div class="views">',ui+'<div class="views">')
    data=sub(data,'The orange ring is the next target.',
             'The orange ring is the next target. The dashed blue circle marks the first predicted crossing for Joint + learned pace. Its center is the gate forecast at the time the nominal flight path reaches the plane. Its radius is a fixed 75 cm. I hide it if the preview has no crossing or the gate is too close to draw.')
    js=text('bounded/player.js')
    updated=text('pulse/ring.js')+'\nplanes[0].prediction='+json.dumps(pred,separators=(',',':'))+';\n'+js
    updated=sub(updated,'  const times=[]',"""  const enable=$('predicted')
  enable.disabled=!sides.some(k=>current(k)===planes[0])
  const times=[]""")
    updated=sub(updated,'    ctx.drawImage(buffer,i*w,0)',"""    ctx.drawImage(buffer,i*w,0)
    const shown=enable.checked && showPrediction(ctx,room,c,local,w,h,i*w)
    $('sensor'+i).dataset.rim=String(shown)""")
    updated=sub(updated,"  $('angle').onchange=draw","  $('angle').onchange=draw\n  $('predicted').onchange=draw")
    return sub(data,js,updated)

def add_bookmarks(html):
    """Seek only after both replay cameras and both pilot menus are ready."""
    handler="""  function openDecision() {
    const q=new URLSearchParams(location.hash.slice(1))
    const seconds=q.get('t')
    if(seconds==null || seconds.trim()==='' || !Number.isFinite(Number(seconds))) return false
    const rival=planes.findIndex(p=>p.controller===q.get('against'))
    if(rival>0){
      for(const [side,index] of [['left',0],['right',rival]]){
        $(side).value=String(index)
        $(side).dataset.last=String(index)
      }
      splits()
    }
    start(false,Number(seconds))
    return true
  }
  addEventListener('hashchange',openDecision)
  if(!openDecision())start()
  requestAnimationFrame(tick)"""
    if handler in html:
        return html
    return sub(html,"  start()\n  requestAnimationFrame(tick)",handler)

def replay(miss=False):
    name='miss' if miss else 'demo'
    if miss and not (DIR/name).is_dir():return
    clip=json.loads(text(DIR/name/'pulse.json'))
    pred=series(clip,name)
    file=Path('missed.html' if miss else 'pace.html')
    raw=file.read_text(encoding='utf8')
    if 'id="predicted"' in raw:
        assert 'planes[0].prediction='+json.dumps(pred,separators=(',',':'))+';' in raw
        result=add_bookmarks(raw)
        if result==raw:return
    else:
        result=add_bookmarks(decorate(raw,pred))
    from bounded.player import packed
    e=json.loads(text(DIR/name/'example.json'))
    views=[json.loads(text(DIR/name/(role+'.json'))) for role in e['records']]
    assert views[0]==clip
    assert packed(views) in result and result.count('<script>')==5
    temp=file.with_suffix('.working')
    with temp.open('x',encoding='utf8',newline='\n') as f:f.write(result)
    assert temp.read_text(encoding='utf8')==result
    assert file.read_text(encoding='utf8')==raw
    temp.replace(file)
    print(file.name,len(pred),'camera frames',h(file)[:16])

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--fixture']:
        film(json.loads(text('pilot-scene.json')),True,True)
    elif len(sys.argv)==1:
        replay()
        replay(True)
    else:raise SystemExit('usage: python -m pulse.scene [--fixture]')
