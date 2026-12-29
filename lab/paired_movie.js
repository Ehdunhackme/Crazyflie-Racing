// Two synchronized replays. Keep the last recorded pose when a run ends.
function pairedMovie(pair){
  const create=(width,height)=>Object.assign(document.createElement('canvas'),{width,height})
  const half=create(960,1080),out=create(1920,1080),ctx=out.getContext('2d')
  const room=Hall.create(half,half.width,half.height)
  const follow=(cam,q,r,V)=>{
    cam.position.copy(q.position).add(V(-.41,-.018*r[9],.114+.008*r[10]))
    cam.lookAt(q.position.clone().add(V(.55,.022*r[9],-.058+.012*r[10])))
    return 60
  }
  // The chase camera is too close to show where the quad missed the ring.
  // Back away on that approach only, framing the aircraft and the actual rim.
  // These camera choices are made from logged geometry, after the race.
  const finish=pair[0].motion.at(-1)
  const mark=17+4*finish[15]
  const a=finish[mark+1]-finish[2],b=finish[mark+2]-finish[3]
  const setback=0.8
  const trigger=pair[1].waiting.indexOf(1)*.1
  const lead=Math.max(.3,Math.min(1.05,finish[0]-trigger))
  const approach=(cam,q,r,V)=>{
    const fov=follow(cam,q,r,V)
    const u=Math.max(0,Math.min(1,(r[0]-finish[0]+lead)/(.94*lead)))
    const w=u*u*(3-2*u)
    const mid=q.position.clone().add(V(0,a*0.36,b*.4))
    cam.position.lerp(q.position.clone().add(V(-setback,-Math.sign(a)*0.68,0.219)),w)
    cam.lookAt(q.position.clone().add(V(.55,.022*r[9],-.058+.012*r[10])).lerp(mid,w))
    return fov
  }
  for(const clip of pair)clip.overlay=false
  return seconds=>{
    for(const [i,clip] of pair.entries()){
      const t=Math.min(seconds,clip.motion.at(-1)[0])
      const r=room.paint(clip,t,i?follow:approach)
      const x=i*half.width
      ctx.drawImage(half,x,0)
      const shade=ctx.createLinearGradient(0,0,0,142)
      shade.addColorStop(0,'rgba(26,33,37,.54)')
      shade.addColorStop(1,'rgba(26,33,37,0)')
      ctx.fillStyle=shade;ctx.fillRect(x,0,960,142)
      ctx.font='500 37px Arial,sans-serif'
      ctx.fillStyle='#fff'
      const label=i?'Wait for a sighting':'Keep flying'
      ctx.fillText(label,x+40,65)
      if(r[16]){
        ctx.textAlign='right'
        ctx.fillText(r[16]===1?'8 / 8':'Miss at gate '+(r[15]+1),x+920,65)
        ctx.textAlign='left'
      }
    }
    ctx.fillStyle='rgba(255,255,255,.92)'
    ctx.fillRect(959,0,2,1080)
    return out.toDataURL('image/jpeg',.96).split(',')[1]
  }
}
