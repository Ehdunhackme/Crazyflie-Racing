function movie(clip){
  const make=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h})
  const cam=make(1920,1080),out=make(1920,1080)
  const room=Hall.create(cam,1920,1080),ctx=out.getContext('2d')
  clip.overlay=false
  return time=>{
    const t=Math.min(time,clip.rows.at(-1)[0])
    const r=room.paint(clip,t,(c,q,r,V)=>{
      c.position.copy(q.position).add(V(-.32,-.021*r[9],.092+.007*r[10]))
      c.lookAt(q.position.clone().add(V(.52,.024*r[9],-.06+.015*r[10])))
      return 55
    })
    ctx.drawImage(cam,0,0)
    return out.toDataURL('image/jpeg',.96).split(',')[1]
  }
}

