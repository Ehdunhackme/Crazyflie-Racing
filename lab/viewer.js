let clip=CASES[0],t=0,playing=false,previous=0,rate=1,room,drag=null
const $=id=>document.getElementById(id)
const end=()=>clip.rows.at(-1)[0]
function draw(){
  const r=room.paint(clip,t,$('angle').value)
  const i=Math.min(clip.rows.length-1,Math.floor(10*t+.00001))
  Hall.sensor($('sensor'),clip,t)
  $('time').value=Math.round(t/end()*2000)
  $('clock').textContent=t.toFixed(2)+' s'
  $('play').textContent=playing?'Pause':t>=end()?'Replay':'Play'
  $('vel').textContent=Math.hypot(...r.slice(8,11)).toFixed(2)+' m/s'
  $('alt').textContent=r[3].toFixed(2)+' m high'
  $('gates').textContent=r[15]+' / 8 gates'
  const gap=i>=clip.start&&i<clip.start+clip.span
  const status=['','Finished','Left course','Missed gate '+(r[15]+1),'Time limit'][r[16]]||
    (gap?'Camera off':clip.images[i].length===1?'Blank frame':'Camera on')
  $('status').textContent=status
  $('status').style.color=gap?'#aa3700':'#313a3b'
  const held=clip===HELD,extended=WAITING.includes(clip),backup=clip===WAITING[1]
  $('compare').hidden=clip!==CASES[0]&&!held&&!extended
  $('compare').setAttribute('aria-pressed',String(extended?backup:held))
  $('compare').textContent=extended?(backup?'Fly without recovery':'Wait for a sighting'):(held?'Resume gate prediction':'Hold the last gate estimate')
  const frozen=held||clip.controller==='staticpos'
  $('which').textContent=extended?(backup?'Recovery enabled.':'Original controller.'):(frozen?'Holding the last estimate during the gap.':'Predicting gate motion during the gap.')
  if(backup&&clip.waiting[i]&&!r[16])$('which').textContent='Braking until the next sighting.'
  $('detect').textContent=r[16]?'Flight ended.':clip.est[i]?
    'Last sighting of gate '+(r[15]+1)+' was '+clip.age[i].toFixed(1)+' s ago.':'No measurement for this gate yet.'
}
function start(flag=false,at=0){t=Math.max(0,Math.min(end(),at));playing=flag&&t<end();previous=performance.now();draw()}
function tick(now){
  if(playing){t=Math.min(end(),t+Math.min(.15,(now-previous)*.001)*rate);if(t===end())playing=false;draw()}
  previous=now;requestAnimationFrame(tick)
}
function setup(){
  const canvas=$('hall'),width=innerWidth<760?960:1600
  room=Hall.create(canvas,width,width*9/16);$('load').hidden=true
  $('play').onclick=()=>start(!playing,t===end()?0:t)
  $('reset').onclick=()=>start()
  $('time').oninput=()=>start(false,end()*$('time').value/2000)
  $('rate').onclick=()=>{rate=({1:2,2:.25,.25:.5,.5:1})[rate];$('rate').textContent=rate+'×'}
  $('angle').onchange=draw
  $('light').onchange=()=>{room.light($('light').value);draw()}
  $('forecast').onchange=()=>{clip.overlay=$('forecast').checked;draw()}
  $('record').onchange=()=>{
    clip=$('record').value==='5'?WAITING[1]:CASES[+$('record').value];clip.overlay=$('forecast').checked
    start(playing,Math.min(end(),t))
  }
  $('jump').onclick=()=>start(true,clip.start*.1-.4)
  $('compare').onclick=()=>{
    const restart=t===0
    clip=WAITING.includes(clip)?(clip===WAITING[0]?WAITING[1]:WAITING[0]):clip===HELD?CASES[0]:HELD
    clip.overlay=$('forecast').checked
    start(restart||playing,restart?clip.start*.1-.4:Math.min(end(),t))
  }
  const station=document.querySelector('.station')
  if(!document.fullscreenEnabled)$('expand').hidden=true
  $('expand').onclick=async()=>document.fullscreenElement?document.exitFullscreen():station.requestFullscreen()
  document.onfullscreenchange=()=>{$('expand').setAttribute('aria-label',document.fullscreenElement?'Exit full screen':'Enter full screen')}
  $('info').onclick=()=>{start(false,t);$('caseInfo').textContent='Course '+clip.seed+', policy seed '+clip.policy+'. Camera off from '+(clip.start/10).toFixed(1)+' to '+((clip.start+clip.span)/10).toFixed(1)+' s.';document.querySelector('dialog').showModal()}
  $('close').onclick=()=>document.querySelector('dialog').close()
  function orbit(x,y,z){$('angle').value='orbit';room.change(x,y,z);draw()}
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
  canvas.onpointermove=e=>{if(drag){orbit(e.clientX-drag[0],e.clientY-drag[1],0);drag=[e.clientX,e.clientY]}}
  canvas.onlostpointercapture=()=>drag=null
  canvas.onwheel=e=>{if($('angle').value==='orbit'){e.preventDefault();orbit(0,0,e.deltaY)}}
  canvas.onkeydown=e=>{const d={ArrowLeft:[-14,0,0],ArrowRight:[14,0,0],ArrowDown:[0,14,0],ArrowUp:[0,-14,0],'+':[0,0,-95],'-':[0,0,95]}[e.key];if(d){e.preventDefault();orbit(...d)}}
  start();requestAnimationFrame(tick)
}
if(location.hash==='#wait'&&WAITING.length===2){clip=WAITING[1];$('record').value='5'}
if(location.hash==='#compare')clip=HELD
if(location.hash==='#miss'){clip=CASES.at(-1);$('record').value=String(CASES.length-1)}
Hall.ready.then(setup).catch(e=>{$('load').hidden=false;$('load').textContent='This replay requires WebGL 2.';throw e})
