// One physical clock for both saved flights. Render the two sides with the
// same camera rules and software. Keep a completed or missed race on its
// terminal frame while the other pilot carries on.
const $ = id => document.getElementById(id)
const board=$('hall'), ctx=board.getContext('2d')
const buffer=document.createElement('canvas')
const w=innerWidth<750?576:864,h=w*9/8
board.width=2*w
board.height=h
const maxTime=c=>c.motion.at(-1)[0]
const current=side=>planes[Number($(side).value)]
const horizon=()=>Math.max(maxTime(current('left')),maxTime(current('right')))
let t=0,last=0,playing=false,rate=1,room,drag
const format=t=>t.toFixed(2)+' s'
const formatFinish=t=>t.toFixed(3)+' s'
const fraction=1.e-6
const values=['','Finish','Left course','Miss','Time limit']
function chase(c,q,r,V){
  c.position.copy(q.position).add(V(-.402,-.018*r[9],.11+.008*r[10]))
  c.lookAt(q.position.clone().add(V(.56,.022*r[9],-.058+.012*r[10])))
  return 60
}
function splits(){
  const pair=[current('left'),current('right')]
  $('sleft').textContent=pair[0].label
  $('sright').textContent=pair[1].label
  $('times').replaceChildren()
  for(let k=0;k<8;k++){
    const hits=pair.map(c=>c.crossings[k])
    const seek=Math.max(...hits.map(v=>v[0]))
    const tr=document.createElement('tr')
    const title=document.createElement('th'),jump=document.createElement('button')
    title.scope='row'
    jump.textContent=String(k+1)
    jump.setAttribute('aria-label','Pause at gate '+(k+1))
    jump.disabled=!(seek>0)
    // First physics sample which includes the later crossing.
    jump.onclick=()=>start(false,Math.ceil(seek*200-1e-6)/200)
    title.append(jump);tr.append(title)
    for(const v of hits){
      const cell=document.createElement('td')
      if(v[0]>0){
        cell.textContent=formatFinish(v[0])+' '
        const space=document.createElement('span')
        space.className='margin'
        const cm=Math.abs(v[4]*100)
        const amount=cm>0&&cm<.05?'<0.05':cm.toFixed(1)
        space.textContent=(v[4]<0?'−':'')+amount+' cm'
        if(v[4]<0)cell.className='miss'
        cell.append(space)
      }else cell.textContent='—'
      tr.append(cell)
    }
    $('times').append(tr)
  }
}
function draw(){
  const mode=$('angle').value
  const sides=['left','right']
  const times=[]
  sides.forEach((side,i)=>{
    const c=current(side), local=Math.min(maxTime(c),t)
    const tick=Math.min(c.images.length-1,Math.floor(local*10+fraction))
    const row=room.paint(c,local,mode==='chase'?chase:mode)
    ctx.drawImage(buffer,i*w,0)
    Hall.sensor($('sensor'+i),c,local)
    $('name'+i).textContent=c.label
    const gate=row[15],reason=row[16]
    const brief=reason?values[reason]+' · '+formatFinish(maxTime(c)):Math.hypot(...row.slice(8,11)).toFixed(2)+' m/s'
    $('read'+i).textContent=gate+'/8 · '+brief
    const gap=tick>=c.start && tick<c.start+c.span
    $('view'+i).textContent=reason?'Last mask':gap?'Camera off':c.images[tick].length===1?'Blank frame':'Camera on'
    $('view'+i).classList.toggle('off',gap&&!reason)
    times.push(c.crossings.filter(z=>z[0]>0 && z[0]<=local+fraction && z[4]>=0).map(z=>z[0]))
  })
  ctx.fillStyle='#fafaf8';ctx.fillRect(w-1,0,2,h)
  const common=Math.min(...times.map(r=>r.length))
  const a=current('left')
  const delta=common?Math.round(1000*(times[0][common-1]-times[1][common-1])):0
  $('lead').textContent=common?
    ('Gate '+common+' · '+(delta===0?'Same time':(delta<0?'Left':'Right')+' leads by '+Math.abs(delta)+' ms')):
    (a.span?'Camera off at '+(a.start/10).toFixed(1)+' s for '+(a.span/10).toFixed(1)+' s':'No forced blackout')
  const end=horizon()
  $('clock').textContent=format(t)
  $('time').value=Math.round(t/end*4000)
  $('time').setAttribute('aria-valuetext',format(t)+' of '+format(end))
  $('play').textContent=playing?'Pause':t>=end?'Replay':'Play'
  $('jump').disabled=!a.span||end<a.start/10
  $('jump').textContent=a.span?'Replay the gap':'No forced gap'
  $('land').textContent=t>=end?'Both flights ended.':''
}
function start(play=false,at=0){
  t=Math.max(0,Math.min(at,horizon()))
  playing=play && t<horizon()
  last=performance.now()
  draw()
}
function tick(now){
  if(playing){
    const end=horizon()
    t=Math.min(end,t+Math.max(0,now-last)*rate/1000)
    if(t===end)playing=false
    draw()
  }
  last=now
  requestAnimationFrame(tick)
}
function setup(){
  room=Hall.create(buffer,w,h)
  $('load').hidden=true
  for(const side of ['left','right']){
    $(side).onchange=()=>{
      const other=side==='left'?'right':'left'
      if($(side).value===$(other).value){
        const old=$(side).dataset.last
        $(other).value=old
        $(other).dataset.last=old
      }
      $(side).dataset.last=$(side).value
      splits()
      start(playing,t)
    }
    $(side).dataset.last=$(side).value
  }
  splits()
  $('play').onclick=()=>start(!playing,t>=horizon()?0:t)
  $('time').oninput=()=>start(false,horizon()*Number($('time').value)/4000)
  $('rate').onclick=()=>{rate=({1:.5,.5:.25,.25:2,2:1})[rate];$('rate').textContent=rate+'×'}
  $('reset').onclick=()=>start()
  $('jump').onclick=()=>start(true,current('left').start/10-.35)
  $('angle').onchange=draw
  $('info').onclick=()=>{start(false,t);$('notes').showModal()}
  $('close').onclick=()=>$('notes').close()
  $('expand').hidden=!document.fullscreenEnabled
  $('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('station').requestFullscreen()
  document.onfullscreenchange=()=>$('expand').setAttribute('aria-label',document.fullscreenElement?'Exit full screen':'Enter full screen')
  function move(x,y,z){$('angle').value='orbit';room.change(x,y,z);draw()}
  board.onpointerdown=e=>{board.focus();board.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
  board.onpointermove=e=>{
    if(!drag)return
    move(e.clientX-drag[0],e.clientY-drag[1],0)
    drag=[e.clientX,e.clientY]
  }
  board.onlostpointercapture=board.onpointercancel=board.onpointerup=()=>drag=null
  board.onwheel=e=>{if($('angle').value==='orbit'){e.preventDefault();move(0,0,e.deltaY)}}
  board.onkeydown=e=>{
    const v={ArrowLeft:[-12,0,0],ArrowRight:[12,0,0],ArrowUp:[0,-12,0],ArrowDown:[0,12,0],'+':[0,0,-65],'-':[0,0,65]}[e.key]
    if(v){e.preventDefault();move(...v)}
    if(e.code==='Space'){e.preventDefault();$('play').click()}
  }
  document.onvisibilitychange=()=>{if(document.hidden && playing)start(false,t)}
  start()
  requestAnimationFrame(tick)
}
Hall.ready.then(setup).catch(e=>{$('load').hidden=false;$('load').textContent='This replay needs WebGL 2.';throw e})
