// The chase view and the input use the same clock. The sensor is a direct
// enlargement of the 112 x 84 label mask, with all dropped frames retained.
function movie(clip){
  const make=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h})
  const cam=make(1920,1080),out=make(1920,1080),mask=make(112,84)
  const room=Hall.create(cam,1920,1080),ctx=out.getContext('2d')
  clip.tracking=[]
  return time=>{
    const t=Math.min(time,clip.motion.at(-1)[0])
    room.paint(clip,t,(c,q,r,V)=>{
      c.position.copy(q.position).add(V(-.32,-.021*r[9],.092+.007*r[10]))
      c.lookAt(q.position.clone().add(V(.52,.024*r[9],-.06+.015*r[10])))
      return 55
    })
    ctx.drawImage(cam,0,0)
    const shown=showPrediction(ctx,room,clip,t,1920,1080)
    Hall.sensor(mask,clip,t)
    const k=Math.min(clip.images.length-1,Math.floor(t*10+1e-7))
    const gap=clip.start<=k && k<clip.start+clip.span
    const x=40,y=40,w=448,h=336
    ctx.save()
    ctx.imageSmoothingEnabled=false
    ctx.fillStyle='#121518'
    ctx.fillRect(x,y,w,h+47)
    ctx.drawImage(mask,x,y,w,h)
    ctx.strokeStyle='rgba(255,255,255,.8)'
    ctx.lineWidth=2
    ctx.strokeRect(x-1,y-1,w+2,h+49)
    ctx.fillStyle='white'
    ctx.font='26px Arial, sans-serif'
    ctx.textBaseline='middle'
    ctx.fillText(gap?'Camera off':'Camera',x+15,y+h+22)
    if(shown){
      ctx.strokeStyle='#77b7ff'
      ctx.lineWidth=4
      ctx.setLineDash([10,6])
      ctx.beginPath()
      ctx.moveTo(x+w-185,y+h+22)
      ctx.lineTo(x+w-142,y+h+22)
      ctx.stroke()
      ctx.textAlign='right'
      ctx.fillText('Forecast',x+w-16,y+h+22)
    }
    ctx.restore()
    return out.toDataURL('image/jpeg',.96).split(',')[1]
  }
}
