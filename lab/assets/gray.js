// Metric world, Z up. The chase camera moves close to the aircraft.
// Geometry is drawn at 1:1 scale. The colour camera pass lives in camera.h.
const Hall=(()=>{
const T=THREE,PI=Math.PI,{sin,cos,abs,max,min}=Math,V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z)
const pigments=['#fa5017','#00a3ae','#f9ae18','#296de0','#e4383a','#1ca666','#8e50dc','#fb6612']
const mats=new Map()
function mat(col){
  if(typeof col!=='string')return col
  if(!mats.has(col))mats.set(col,new T.MeshStandardMaterial({color:col,roughness:.68,metalness:.12}))
  return mats.get(col)
}
const flat=color=>new T.MeshBasicMaterial({color})
function tex(w,h,paint){
  let a=document.createElement('canvas');a.width=w;a.height=h
  paint(a.getContext('2d'),w,h)
  let t=new T.CanvasTexture(a);t.colorSpace=T.SRGBColorSpace;t.anisotropy=4
  return t
}
let seed=109
function rand(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
function box(g,x,y,z,l,w,h,m){return mesh(g,new T.BoxGeometry(l,w,h),x,y,z,m)}
function mesh(g,geo,x,y,z,m){
  const o=new T.Mesh(geo,mat(m));o.position.set(x,y,z)
  o.castShadow=o.receiveShadow=true;g.add(o);return o
}
function cylinder(g,x,y,z,r,h,m,n=12){
  const o=mesh(g,new T.CylinderGeometry(r,r,h,n),x,y,z,m);o.rotation.x=PI/2;return o
}
function rod(g,a,b,r,m,n=8){
  const dir=b.clone().sub(a),p=a.clone().lerp(b,.5)
  let o=mesh(g,new T.CylinderGeometry(r,r,dir.length(),n),p.x,p.y,p.z,m)
  o.quaternion.setFromUnitVectors(V(0,1,0),dir.normalize());return o
}
function group(g){const o=new T.Group();g.add(o);return o}
// Bake fixed transforms and batch static surfaces by material.
function batch(g){
  const sets=new Map()
  for(let o of g.children.slice())if(o.isMesh){
    let m=o.material;if(!sets.has(m))sets.set(m,[])
    o.updateMatrix()
    let geo=o.geometry.index?o.geometry.toNonIndexed():o.geometry
    sets.get(m).push(geo.applyMatrix4(o.matrix));g.remove(o)
  }
  for(let [m,gs] of sets){
    const out=new T.BufferGeometry()
    for(let k of ['position','uv','normal']){
      let size=k==='uv'?2:3,n=gs.reduce((s,a)=>s+a.attributes.position.count,0)
      let arr=new Float32Array(n*size),off=0
      for(let geo of gs){
        if(geo.attributes[k])arr.set(geo.attributes[k].array,off)
        off+=geo.attributes.position.count*size
      }
      out.setAttribute(k,new T.BufferAttribute(arr,size))
    }
    const q=mesh(g,out,0,0,0,m);q.castShadow=!m.isMeshBasicMaterial
  }
}
const ready=Promise.resolve()
function aircraft(parent,renderer,studio=false){
  const q=group(parent),body=group(q),props=[],lights=[],ghosts=[]
  body.scale.setScalar(.001)
  function environment(){
    const w=768,h=384,data=new Float32Array(w*h*4)
    const panel=(u,v,x,y,width,height,blur)=>{
      let a=abs(u-x);a=min(a,1-a)
      return max(0,min(1,(width-a)/blur))*max(0,min(1,(height-abs(v-y))/blur))
    }
    for(let j=0;j<h;j++)for(let i=0;i<w;i++){
      let u=i/w,v=j/h,k=4*(j*w+i)
      const strip=panel(u,v,.18,.57,.029,.22,.008)*5+panel(u,v,.79,.59,.058,.23,.012)*4
      const warm=panel(u,v,.53,.5,.018,.18,.008)*6
      const top=panel(u,v,.65,.81,.32,.066,.033)*2.8
      const base=.035+.13*(1-v)
      data.set([base+strip*.82+warm+top,base+strip*.96+warm*.74+top,base+strip*1.15+warm*.51+top,1],k)
    }
    const hdr=new T.DataTexture(data,w,h,T.RGBAFormat,T.FloatType)
    hdr.mapping=T.EquirectangularReflectionMapping;hdr.needsUpdate=true
    const gen=new T.PMREMGenerator(renderer)
    const m=gen.fromEquirectangular(hdr).texture;gen.dispose();hdr.dispose();return m
  }
  const env=environment()
  const finish=(color,metalness,roughness,extra={})=>new T.MeshStandardMaterial({color,metalness,roughness,envMap:env,envMapIntensity:studio?.78:.64,...extra})
  const nickel=finish('#d3d7da',.96,.24),gold=finish('#e4b46c',.86,.24),nylon=finish('#424950',.03,.43),rubber=finish('#23272a',.09,.57)
  const pcb=finish('#142929',.29,.42),solder=finish('#c3b8ac',.79,.36),cap=finish('#ac8d65',.21,.43)
  const orange=finish('#df7807',.39,.29),red=finish('#a62014',.06,.34),silicon=finish('#16171b',.17,.38)
  const foil=finish('#9fa6ae',.83,.33),titanium=finish('#677079',.87,.23)
  const prop=finish('#3b454b',.06,.28,{side:T.DoubleSide,transparent:!studio,opacity:studio?1:.18,depthWrite:studio})
  function part(name,material,target=body){
    const [a,b]=CAD[name].map(s=>Uint8Array.from(atob(s),v=>v.charCodeAt(0)).buffer)
    const indexed=new T.BufferGeometry()
    const coords=Float32Array.from(new Int16Array(a),v=>v*.002)
    indexed.setAttribute('position',new T.BufferAttribute(coords,3))
    indexed.setIndex(new T.BufferAttribute(new Uint16Array(b),1))
    const geom=indexed.toNonIndexed();geom.computeVertexNormals()
    // Keep sharp machined edges, smooth curved surfaces.
    const normals=geom.attributes.normal,byVertex={}
    indexed.index.array.forEach((i,j)=>(byVertex[i]??=[]).push(j))
    for(let indices of Object.values(byVertex)){
      const ns=indices.map(i=>V().fromBufferAttribute(normals,i))
      indices.forEach((idx,i)=>{
        const n=V()
        for(let m of ns)if(ns[i].dot(m)>.7)n.add(m)
        n.normalize();normals.setXYZ(idx,n.x,n.y,n.z)
      })
    }
    geom.setAttribute('uv',new T.BufferAttribute(new Float32Array(normals.count*2),2))
    return mesh(target,geom,0,0,0,material)
  }
  part('motors',nickel);part('motor-holder',nylon);part('pcb',pcb)
  part('connectors',rubber);part('connector-pins',gold);part('battery',foil);part('battery-holder',silicon)
  function cable(points,r,material){
    mesh(body,new T.TubeGeometry(new T.CatmullRomCurve3(points.map(p=>V(...p))),26,r,8),0,0,0,material)
  }
  const label=tex(768,384,(c,w,h)=>{
    c.fillStyle='#e3e1d6';c.fillRect(0,0,w,h)
    c.fillStyle='#1d2225';c.fillRect(0,0,41,h)
    c.font='bold 89px Arial';c.fillText('250 mAh',68,104)
    c.font='bold 53px Arial';c.fillText('3.7 V   0.925 Wh',73,179)
    c.fillStyle='#dc531c';c.fillRect(72,206,616,10)
    c.fillStyle='#191c1f';c.font='36px Arial';c.fillText('1S    LiPo    /    25C',70,266)
    for(let j=0;j<119;j++)c.fillRect(72+5*j,291,rand()*4+1,61)
    c.font='bold 70px Arial';c.fillText('+',644,92)
  })
  const label2=tex(512,256,(c,w,h)=>{
    c.fillStyle='#d9dcd6';c.fillRect(0,0,w,h);c.fillStyle='#232625'
    c.font='bold 39px Arial';c.fillText('LITHIUM POLYMER',24,62)
    c.font='26px Arial';c.fillText('RECHARGEABLE    /    LiPo',24,106)
    c.fillRect(24,127,455,3)
    c.fillStyle='#353532';c.font='24px Arial';c.fillText('1S    •    3.7V     /    250mAh',24,182)
  })
  for(let sign of [-1,1]){
    mesh(body,new T.PlaneGeometry(15.4,6.65),0,sign*5.45,5.64,finish('#ffffff',.09,.46,{map:sign===1?label:label2}))
    box(body,0,sign*12.36,2.1,19.12,2.22,7.1,orange)
    box(body,0,sign*13.4,1.9,17,.52,6.3,orange)
    box(body,sign*9.53,0,1.84,.25,23,4.84,foil)
    for(let j=-4;j<=4;j++)box(body,sign*9.63,j*2.4,2.2,.11,.041,5.7,titanium)
  }
  cable([[3,13,2],[6,16,4],[10,16.8,6],[15,14.9,5],[17,11,1],[15.8,6.7,-1.5]],.59,red)
  cable([[0,13,2],[3,16.2,5.5],[9,17,7.3],[16,15,5.7],[18,10,1],[16.9,6.7,-1.5]],.59,rubber)
  box(body,15.18,6,-.81,3.7,4.2,2.7,nylon)
  // Underside MCU, passives, pads and traces.
  box(body,0,-1,-4.15,7.8,7.8,1.03,silicon)
  for(let i=0;i<4;i++){
    const row=group(body);row.rotation.z=i*PI/2
    for(let j=-7;j<=7;j++)box(row,j*.475,4.36,-3.97,.22,1.09,.42,solder)
    row.position.y=-1;batch(row)
  }
  const mark=tex(512,512,c=>{
    c.fillStyle='#202226';c.fillRect(0,0,512,512);c.fillStyle='#8c8c87'
    c.font='bold 46px monospace';c.fillText('STM32F4',50,211);c.font='34px monospace';c.fillText('ARM   M4',53,270);c.fillRect(48,54,22,22)
  })
  mesh(body,new T.PlaneGeometry(7.8,7.8),0,-1,-4.68,finish('#ffffff',.2,.62,{map:mark})).rotation.x=PI
  for(let sign of [-1,1]){
    for(let j=0;j<12;j++){
      const y=-9.9+j*1.76,x=sign*(6.7+.8*(j%3))
      box(body,x,y,-4.04,1.44,.83,.74,j%2?cap:rubber)
      for(let k of [-1,1])box(body,x+k*.67,y,-4.01,.35,.86,.83,solder)
      box(body,x*.85,y,-3.664,4,.084,.035,gold)
    }
    for(let j=0;j<10;j++)cylinder(body,sign*12.85,-9+j*2,-3.68,.34,.08,gold)
    for(let j=-3;j<=3;j++)box(body,j*1.2,sign*10,-4.1,.69,1.34,.88,silicon)
  }
  box(body,-14,0,-3.8,4.2,7.45,2.6,nickel)
  box(body,-16.15,0,-3.82,.31,6.4,1.74,silicon)
  box(body,-16.32,0,-3.82,.1,4.51,.33,gold)
  // A small optical module represents the simulator's camera.
  box(body,11,0,-5.96,9,13,4.7,pcb)
  box(body,15,0,-5.98,4,10,7.62,rubber)
  for(let [x,r,m] of [[17,4.3,titanium],[18,4.1,silicon],[19,3.6,titanium],[20,3.25,rubber],[20.55,2.75,finish('#172b43',.45,.09)]]){
    rod(body,V(x,0,-6+(x-17)*.19),V(x+.84,0,-6+(x-16.16)*.19),r,m,40)
  }
  const glass=finish('#0d1e2b',.51,.068,{envMapIntensity:1.68})
  const dome=mesh(body,new T.SphereGeometry(2.57,56,26),21.34,0,-5.16,glass)
  dome.scale.x=.18;dome.rotation.y=-.19
  const bezel=mesh(body,new T.TorusGeometry(2.67,.074,10,60),21.4,0,-5.16,titanium)
  bezel.rotation.y=PI/2-.19
  const plume=tex(96,96,c=>{
    let a=c.createRadialGradient(48,48,0,48,48,48)
    a.addColorStop(0,'#ffffffff');a.addColorStop(.19,'#ffffff85');a.addColorStop(.46,'#ffffff20');a.addColorStop(1,'#ffffff00')
    c.fillStyle=a;c.fillRect(0,0,96,96)
  })
  for(let [i,[a,b]] of [[1,-1],[1,1],[-1,1],[-1,-1]].entries()){
    let x=32.5*a,y=32.5*b
    for(let h of [-6.3,-5.95,6.18])cylinder(body,x,y,h,3.51,.18,titanium,44)
    cylinder(body,x,y,7.05,2.1,.36,titanium,44)
    cylinder(body,x,y,7.51,1.16,.63,gold,24)
    for(let j of [1,-1]){
      const off=j*.45
      cable([[x,y,-7],[x-3*a,y+off,-9.8],[x-6*a,y-4*b+off,-10],[x-9*a,y-9*b+off,-6.35],[17*a,16*b+off,-4.65],[12*a,12*b+off,-3.75]],.285,j===1?(a*b>0?red:finish('#22436b',.2,.37)):rubber)
    }
    box(body,15.7*a,15.7*b,-4.5,3.1,2.72,1.82,nylon)
    box(body,16*a,14*b,-1.76,2.73,1.43,.49,solder)
    const m=flat(a>0?new T.Color(1.4,5.6,11):new T.Color(14,.18,.018))
    const led=mesh(body,new T.BoxGeometry(1.85,1.16,1.03),16*a,14*b,-1.07,m)
    led.rotation.z=a*b*.78
    const gl=new T.Sprite(new T.SpriteMaterial({map:plume,color:a>0?0x54c7ff:0xff3004,blending:T.AdditiveBlending,depthWrite:false}))
    gl.position.set(16*a,14*b,-.31);gl.scale.setScalar(10);body.add(gl)
    lights.push([m,gl,m.color.clone()])
    const p=group(body);p.position.set(x,y,12)
    const blade=part(i%2?'PropR':'PropL',prop,p)
    ghosts.push([])
    if(!studio){
      for(let j of [-3,-2,-1,1,2,3]){
        const ghost=blade.clone()
        ghost.material=prop.clone();ghost.material.opacity=[0,.092,.063,.046][Math.abs(j)]
        ghosts[i].push([j,ghost])
        ghost.castShadow=false;p.add(ghost)
      }
    }
    cylinder(p,0,0,1.82,.49,.12,titanium)
    if(!studio){
      const trail=tex(192,192,(c,w,h)=>{
        for(let k=4;k<95;k++){
          c.strokeStyle='rgba(76,84,89,'+(.11+(1-k/100)*.21+rand()*.05)+')'
          c.lineWidth=1;c.beginPath();c.arc(96,96,k,0,PI*2);c.stroke()
        }
      })
      mesh(p,new T.PlaneGeometry(47,47),0,0,0,new T.MeshBasicMaterial({map:trail,side:T.DoubleSide,transparent:true,depthWrite:false}))
    }
    props.push(p)
  }
  batch(body)
  // Infer a visual rotor speed from the four applied forces in the trace.
  // kF is the zero-intercept fit to the Bitcraze 2.x stand measurements.
  // The phase history is indexed by simulated time so scrubbing is reversible.
  const phaseTable=new WeakMap()
  const omega=force=>Math.sqrt(Math.max(force,0)/2.43265e-10)*PI/30
  function phases(rows){
    if(phaseTable.has(rows))return phaseTable.get(rows)
    const table=new Float64Array(rows.length*4)
    for(let j=1;j<rows.length;j++){
      const dt=rows[j][0]-rows[j-1][0]
      for(let i=0;i<4;i++)
        table[j*4+i]=table[(j-1)*4+i]+dt*omega(rows[j][11+i])
    }
    phaseTable.set(rows,table)
    return table
  }
  function spin(time,amount=1,on=1,rows=null){
    lights.forEach(([m,gl,color])=>{m.color.copy(color).multiplyScalar(on);gl.material.opacity=on*.84})
    const phase=rows?phases(rows):null
    const ix=rows?min(rows.length-1,Math.floor(time*200)):0
    const next=rows?min(rows.length-1,ix+1):0
    props.forEach((p,i)=>{
      const speed=omega(rows?rows[next][11+i]:.027*9.81/4)
      const travel=phase?phase[4*ix+i]+(ix===next?0:(time-rows[ix][0])*speed):time*speed
      p.rotation.z=(i%2?-1:1)*travel*amount+(.41+i*.68)
      for(let [j,g] of ghosts[i])g.rotation.z=j*.00016*speed*amount
    })
  }
  spin(0)
  return {q,props,spin}
}
function sample(rows,t,hz=10){
  if(t>=rows.at(-1)[0])return rows.at(-1)
  const k=min(rows.length-2,Math.floor(t*hz+1e-6)),a=rows[k],b=rows[k+1]
  const u=max(0,min(1,(t-a[0])/(b[0]-a[0])))
  return a.map((v,i)=>{
    if(i===15||i===16)return v
    if(i>=1&&i<=3){
      const dt=b[0]-a[0]
      return v+(b[i]-v)*u*u*(3-2*u)+dt*u*(1-u)*((1-u)*a[i+7]-u*b[i+7])
    }
    return v+(b[i]-v)*u
  })
}

function create(canvas,width=1280,height=720){
  const renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance',preserveDrawingBuffer:true})
  renderer.setSize(width,height,false)
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFSoftShadowMap
  const scene=new T.Scene(),cam=new T.PerspectiveCamera(56,width/height,.027,110)
  scene.background=new T.Color('#d9dcdd')
  scene.fog=new T.Fog('#d9dcdd',3,24)
  const sky=new T.HemisphereLight('#f6f8ff','#c9c7c6',1.47)
  sky.position.set(0,0,1)
  const sun=new T.DirectionalLight('#fffbef',2.35)
  sun.position.set(5,-6,17);sun.target.position.set(15,0,0)
  sun.castShadow=true
  Object.assign(sun.shadow.camera,{left:-19,right:19,bottom:-19,top:19,near:.1,far:50})
  sun.shadow.camera.updateProjectionMatrix()
  sun.shadow.mapSize.set(2048,2048);sun.shadow.normalBias=.006;sun.shadow.bias=-.00015
  scene.add(sun,sun.target,sky)
  const map=tex(512,512,(c,w,h)=>{
    c.fillStyle='#b4b8bc';c.fillRect(0,0,w,h)
    c.fillStyle='#989ca0';c.fillRect(0,0,w,4);c.fillRect(0,0,4,h)
    c.fillStyle='#818488';c.fillRect(0,0,20,4);c.fillRect(0,0,4,20)
  })
  map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.set(144,144)
  const floor=mesh(scene,new T.PlaneGeometry(144,144),15,0,0,new T.MeshStandardMaterial({map,roughness:1}))
  floor.castShadow=false
  const {q,spin}=aircraft(scene,renderer)
  const hoops=Array.from({length:8},()=>{
    const ring=group(scene),base=new T.MeshStandardMaterial({color:'#f25316',roughness:.66})
    const band=(offset,len,thick,material)=>{
      const m=mesh(ring,new T.TorusGeometry(1,thick,16,Math.max(14,Math.ceil(24*len)),len),0,0,0,material)
      m.rotation.order='YXZ';m.rotation.y=PI/2;m.rotation.z=offset
    }
    band(0,PI*2,.048,base)
    for(let j=0;j<4;j++)band(j*PI/2-.077,.154,.0495,'#fafafa')
    return {ring,base}
  })
  function light(k){
    sky.intensity=k==='cloud'?2.12:k==='late'?.88:1.47
    sun.intensity=k==='cloud'?.88:k==='late'?1.52:2.35
    scene.background.set(k==='cloud'?'#eeeeef':k==='late'?'#afb3b7':'#d9dcdd')
    scene.fog.color.copy(scene.background)
  }
  let orbit=.72,elev=.43,dist=.18
  function paint(clip,t,mode='chase'){
    const r=clip.motion?sample(clip.motion,t,200):sample(clip.rows,t),[,x,y,z,w,a,b,d]=r
    q.position.set(x,y,z);q.quaternion.set(a,b,d,w).normalize()
    q.visible=mode!=='pilot'
    spin(t,1,1,clip.motion)
    hoops.forEach(({ring,base},j)=>{
      const [X,Y,Z,R]=r.slice(17+4*j,21+4*j)
      ring.position.set(X,Y,Z);ring.scale.setScalar(R)
      base.color.set(j===Math.min(7,r[15])?'#f04a13':'#535c66')
    })
    let lens=56
    cam.up.set(0,0,1)
    if(mode==='pilot'){
      lens=90
      cam.position.copy(q.position)
      cam.up.applyQuaternion(q.quaternion)
      cam.lookAt(q.position.clone().add(V(cos(.19),0,sin(.19)).applyQuaternion(q.quaternion)))
    }else if(mode==='orbit'){
      cam.position.set(x-dist*cos(orbit)*cos(elev),y-dist*sin(orbit)*cos(elev),max(.08,z+dist*sin(elev)))
      cam.lookAt(q.position)
    }else if(mode==='wide'){
      cam.position.set(x-2.4,-5.9,3.4)
      cam.lookAt(x+1.45,0,2.1);lens=51
    }else{
      cam.position.set(x-.238,y-.013*r[9],z+.069+.007*r[10])
      cam.lookAt(x+.42,y+.032*r[9],z-.046+.021*r[10])
    }
    if(typeof mode==='function')lens=mode(cam,q,r,V)
    if(cam.fov!==lens){cam.fov=lens;cam.updateProjectionMatrix()}
    renderer.render(scene,cam)
    return r
  }
  function change(dx,dy,zoom){
    orbit+=dx*.008;elev=max(-1.28,min(1.4,elev+dy*.008));dist=max(.108,min(6,dist*Math.exp(zoom*.001)))
  }
  return {paint,change,renderer,light}
}
function sensor(canvas,clip,t){
  const i=min(clip.images.length-1,Math.floor(t*10+1e-7))
  const c=canvas.getContext('2d'),arr=clip.images[i]
  c.fillStyle='#121518';c.fillRect(0,0,112,84)
  let pos=0
  for(const run of arr){
    const k=run%10,count=Math.floor(run/10)
    if(k){
      c.fillStyle=pigments[k-1]
      for(let v=pos;v<pos+count;v++)c.fillRect(v%112,Math.floor(v/112),1,1)
    }
    pos+=count
  }
  return clip.tracking[i]
}
return {create,sensor,sample,pigments,ready,aircraft}
})()
