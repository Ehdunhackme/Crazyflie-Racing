// Reuse both physical cameras and the same forecast published in the replay.
function vertical(clip){
  const make=(width,height)=>Object.assign(document.createElement('canvas'),{width,height})
  const W=1080, A=624, B=810, Y=630, H=1440
  const chase=make(W,A),fpv=make(W,B),out=make(W,H)
  const world=Hall.create(chase,W,A),lens=Hall.create(fpv,W,B)
  const ctx=out.getContext('2d',{alpha:false})
  clip.tracking=[]
  const hud=(x,y,str,legend=false)=>{
    ctx.save()
    ctx.fillStyle='rgba(18,22,26,0.76)'
    ctx.font='500 29px Arial,sans-serif'
    const lead=legend?68:0,w=Math.ceil(ctx.measureText(str).width)+32+lead
    ctx.fillRect(x,y,w,50)
    ctx.fillStyle='#fff'
    ctx.textBaseline='middle'
    ctx.fillText(str,x+16+lead,y+26)
    if(legend){
      ctx.strokeStyle='#85c0ff'
      ctx.lineWidth=5;ctx.setLineDash([13,8])
      ctx.beginPath();ctx.moveTo(x+17,y+25);ctx.lineTo(x+72,y+25);ctx.stroke()
    }
    ctx.restore()
  }
  return i=>{
    const t=Math.min(i/60,clip.motion.at(-1)[0]),k=Math.floor(t*10+1e-7)
    const gap=k>=clip.start&&k<clip.start+clip.span
    const r=world.paint(clip,t,(c,q,row,V)=>{
      c.position.copy(q.position).add(V(-.32,-.021*row[9],.092+.007*row[10]))
      c.lookAt(q.position.clone().add(V(.52,.024*row[9],-.06+.015*row[10])))
      return 55
    })
    ctx.drawImage(chase,0,0)
    const a=showPrediction(ctx,world,clip,t,W,A)
    ctx.fillStyle='#21282d'
    ctx.fillRect(0,A,W,Y-A)
    const v=lens.paint(clip,t,'pilot')
    if(v[1]!==r[1]||v[15]!==r[15])throw Error('camera drift')
    ctx.save()
    ctx.translate(0,Y)
    if(gap){
      ctx.fillStyle='#14191f'
      ctx.fillRect(0,0,W,B)
    }else ctx.drawImage(fpv,0,0)
    const b=showPrediction(ctx,lens,clip,t,W,B,0,gap)
    hud(25,B-75,gap?'Camera off':'Onboard render')
    ctx.restore()
    hud(25,25,'Forecast',true)
    const data=[i,k,r[15],a,b,gap]
    return [data,out.toDataURL('image/jpeg',.975).split(',')[1]]
  }
}
