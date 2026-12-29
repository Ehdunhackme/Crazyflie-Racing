// Points and ring come only from the one-second imagination recorded at this tick.
  const cyan=new T.MeshBasicMaterial({color:0x006a9e,transparent:true,opacity:.82,depthWrite:false})
  const ghost=new T.Group();scene.add(ghost)
  for(let j=0;j<20;j++){
    const m=new T.Mesh(new T.TorusGeometry(1,.018,6,7,.192),cyan)
    m.rotation.order='YXZ';m.rotation.y=PI/2;m.rotation.z=j*PI/10
    ghost.add(m)
  }
  const dots=Array.from({length:30},()=>{
    const m=new T.Mesh(new T.SphereGeometry(1,7,5),cyan)
    scene.add(m);return m
  })
  function predict(clip,t,r){
    const tick=Math.min(clip.rows.length-1,Math.floor(t*10+.00001))
    const ring=clip.pred[tick],path=clip.trail[tick]
    const visible=!r[16]&&clip.overlay!==false
    ghost.visible=!!ring&&visible&&ring[0]>r[1]+.1
    if(ghost.visible){ghost.position.set(...ring);ghost.scale.setScalar(.75)}
    let prev=clip.rows[tick].slice(1,4)
    path.forEach((point,j)=>{
      for(let h=0;h<3;h++){
        const m=dots[3*j+h],f=(h+1)/3
        m.position.set(...point.map((a,i)=>prev[i]*(1-f)+a*f))
        const depth=m.position.x-r[1]
        m.visible=visible&&depth>.07
        m.scale.setScalar(.005+.004*Math.max(0,depth))
      }
      prev=point
    })
  }
