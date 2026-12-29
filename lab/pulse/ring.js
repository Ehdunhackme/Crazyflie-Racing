// Shared by the film and the synchronized viewer. A dotted rim is a graphics
// annotation in the current view, never an additional sensor reading.
function showPrediction(ctx,room,clip,t,w,h,origin=0){
  const tick=Math.floor(t*10+1e-7)
  const future=clip.prediction?.[tick]
  if(!future || t>=clip.motion.at(-1)[0])return false
  const [x,y,z]=future
  const pose=Hall.sample(clip.motion,t,200)
  if(x<pose[1]+.13)return false
  const lens=room.projection, p=new THREE.Vector3()
  const line=new Path2D(),r=.75
  let active=false,count=0
  for(let i=0;i<=192;i++){
    const angle=i*Math.PI/96
    p.set(x,y+r*Math.cos(angle),z+r*Math.sin(angle))
    p.applyMatrix4(lens.matrixWorldInverse)
    if(p.z>=-.075){active=false;continue}
    p.applyMatrix4(lens.projectionMatrix)
    const u=w*(1+p.x)*.5,v=h*(1-p.y)*.5
    if(active)line.lineTo(u,v)
    else line.moveTo(u,v)
    active=true
    if(u>=0 && u<=w && v>=0 && v<=h)count++
  }
  if(count===0)return false
  ctx.save()
  ctx.translate(origin,0)
  ctx.beginPath()
  ctx.rect(0,0,w,h)
  ctx.clip()
  // Keep the rim legible on the grey wall and near the orange gate.
  const scale=Math.max(.6,h/1080)
  ctx.setLineDash([17*scale,11*scale])
  ctx.lineCap='butt'
  ctx.lineJoin='round'
  ctx.lineWidth=7.5*scale
  ctx.strokeStyle='rgba(251,254,255,.9)'
  ctx.stroke(line)
  ctx.lineWidth=4.8*scale
  ctx.strokeStyle='#095cca'
  ctx.stroke(line)
  ctx.restore()
  return true
}
