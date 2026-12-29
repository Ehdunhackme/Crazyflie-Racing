// Gate six from a common camera. All positions below are in the same world.
// Both panels follow the mean of the two recorded positions. The camera
// moves to a fixed viewpoint before the first crossing. Its yaw and pitch
// ease in place so the gate stays legible throughout the pullback.
function frameView(a,b,t,split,x){
  const ease=p=>{const z=Math.min(1,Math.max(0,p));return z*z*(3-2*z)}
  const u=ease((t-split-.03)/.8),distance=.47+1.65*ease((t-split+.15)/.89)
  const yaw=(1-u)*(.31+.071*a[9])-.64*u, pitch=(1-u)*(.035+.066*a[10])-.29*u
  const direction=[Math.cos(yaw)*Math.cos(pitch),Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch)]
  const center=[x,1.015,2.74]
  const focus=direction.map((n,j)=>(1-u*u)*(a[j+1]+b[j+1])*.5+u*u*center[j])
  focus[2]+=.174*distance*(1-u)
  const eye=direction.map((n,j)=>focus[j]-n*distance)
  return {focus,eye,yaw,pitch,fov:58-2*u}
}

function atGate(pair, split){
  const make=(width,height)=>Object.assign(document.createElement('canvas'),{width,height})
  const pixels=make(960,1080), out=make(1920,1080), ctx=out.getContext('2d')
  const room=Hall.create(pixels,960,1080)
  const gate=pair[0].motion.at(-1)[15]
  const done=pair[0].motion.at(-1)[0]
  const frames=pair.map(c=>c.crossings[gate])
  const x=pair[0].motion.at(-1)[17+gate*4]
  const signed=m=>(m>0?'+':'−')+Math.abs(m*100).toFixed(1)+' cm'
  const label=['Original command','Forced increase · 0.2 s']
  for(const c of pair)c.overlay=false
  return at=>{
    const t=Math.min(done,at)
    const [a,b]=pair.map(c=>Hall.sample(c.motion,t,200))
    const {eye,focus,fov}=frameView(a,b,t,split,x)
    const camera=(cam,q,r,V)=>{
      cam.position.set(...eye)
      cam.lookAt(V(...focus))
      return fov
    }
    pair.forEach((c,j)=>{
      room.paint(c,t,camera)
      const side=960*j
      ctx.drawImage(pixels,side,0)
      const shade=ctx.createLinearGradient(0,0,0,154)
      shade.addColorStop(0,'rgba(22,29,32,.77)')
      shade.addColorStop(1,'rgba(22,29,32,0)')
      ctx.fillStyle=shade
      ctx.fillRect(side,0,960,154)
      ctx.font='500 38px Arial,sans-serif'
      ctx.fillStyle='white'
      ctx.fillText(label[j],side+40,68)
      if(t>=frames[j][0]){
        ctx.textAlign='right'
        const margin=frames[j][4]
        ctx.fillText((margin<0?'Miss  ':'Clear  ')+signed(margin),side+920,68)
        ctx.textAlign='left'
      }
    })
    ctx.fillStyle='rgba(255,255,255,.91)'
    ctx.fillRect(959,0,2,1080)
    return out.toDataURL('image/jpeg',.96).split(',')[1]
  }
}
