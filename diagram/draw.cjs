const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const lib=require
const {transformSync}=lib('next/dist/build/swc')
const React=lib('react')
const {renderToStaticMarkup}=lib('react-dom/server')
const {chromium}=lib('playwright')
const target=path.resolve(process.argv[2]||'output')
fs.mkdirSync(target,{recursive:true})
const tape=JSON.parse(fs.readFileSync(path.join(__dirname,'../lab/pulse/figure.json'),'utf8'))
assert.equal(tape.fixture,false)
const source=fs.readFileSync(path.join(__dirname,'glyphs.tsx'),'utf8')
const {code}=transformSync(source+'\nexport { Mask, Quad, GateTrace, Trajectory };',{
  filename:'crazyflie-step.tsx',module:{type:'commonjs'},
  jsc:{parser:{syntax:'typescript',tsx:true},target:'es2022',transform:{react:{runtime:'automatic'}}}
})
const definitions={}
const classes=new Proxy({},{get:(_,key)=>key==='__esModule'?false:key})
const resolver=n=>n.endsWith('.json')?tape:n.endsWith('.css')?classes:lib(n)
Function('exports','require',code)(definitions,resolver)
const palette={
  light:{bg:'#ffffff',strong:'#1c2025',text:'#30343b',muted:'#565e66',detail:'#f6f7f8',line:'#d2d6da',flow:'#40464c',mint:'#126c58',own:'#b44b34',small:'#2567a1',medium:'#896515',large:'#76509a'},
  dark:{bg:'#141414',strong:'#f5f5f5',text:'#d0d0d0',muted:'#adadad',detail:'#1e1e1e',line:'#383838',flow:'#b6b6b6',mint:'#81c8b5',own:'#ef8d7c',small:'#86acd9',medium:'#d2b466',large:'#b69dd7'}
}
const width=840,height=502
const shot=tape.frames[tape.initial]
const graphic=(name,props={})=>renderToStaticMarkup(React.createElement(definitions[name],{r:shot,...props}))
function sheet(theme){
 const v=palette[theme]
 const args=Object.entries(v).map(([k,val])=>'--'+(['own','small','medium','large'].includes(k)?'chart-':'')+k+':'+val).join(';')
 const title=(x,y,s,color=v.strong,size=17,anchor='middle',weight=500)=>
   `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}" fill="${color}">${s}</text>`
 const group=(x,y,letter,name,color)=>title(x,y,letter,color,17,'start',600)+title(x+23,y,name,v.strong,17,'start',600)
 const path=(d,color=v.flow,extra='')=>`<path d="${d}" fill="none" stroke="${color}" stroke-width="1.3" ${extra}/>`
 const line=(d,train=false)=>path(d,train?v.large:v.flow,`marker-end="url(#${train?'update':'arrow'})"`+(train?' stroke-dasharray="5 4"':''))
 const box=(x,y,w,h,color,lines=[],slant=0)=>{
   const d=`M${x} ${y} h${w} l${-slant} ${h} h${2*slant-w} Z`
   return `<g><path d="${d}" fill="${color}" fill-opacity=".048" stroke="${color}" stroke-width="1.3"/>`+
    lines.map((s,i)=>title(x+w/2,y+h/2+6+(i-(lines.length-1)/2)*21,s,color)).join('')+'</g>'
 }
 const trace=['Forward','Lateral','Vertical'].map((name,i)=>{
    const bot=94+i*52,c=[v.mint,v.small,v.large][i],x=t=>700+117*t/(tape.frames.length-1),y=f=>bot-f.applied[i]*10
    return title(700,bot-18,name,c,15,'start')+path('M700 '+bot+'H817',v.line)+
      path(tape.frames.map((f,j)=>(j?'L':'M')+x(j).toFixed(1)+' '+y(f).toFixed(1)).join(''),c)+
      `<circle cx="${x(shot.tick)}" cy="${y(shot)}" r="3.3" stroke="${v.bg}" fill="${c}"/>`
 }).join('')
 const steps=(x,y,n,col)=>Array.from({length:n},(_,i)=>`<rect x="${x+110*i/n}" y="${y}" width="${110/n-3}" height="7" stroke="${col}" fill="${col}" fill-opacity="${.08+.36*i/n}"/>`).join('')
 return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc" style="${args};font-family:Arial,Helvetica,sans-serif">
 <title id="title">Crazyflie flight controller and training</title>
 <desc id="desc">Read left to right. A gate predictor and a flight model feed the residual actor. The planner corrects its command. A pace network can change forward tilt before limits are applied. Training combines physics gradients and costs from paired flights for the actor. A separate return comparison trains the pace network.</desc>
 <defs>${['arrow','update'].map((a,i)=>`<marker id="${a}" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8Z" fill="${i?v.large:v.flow}"/></marker>`).join('')}</defs>
 <rect width="100%" height="100%" fill="${v.bg}"/>
 ${group(21,31,'A','Flight at 10 Hz',v.small)}
 ${line('M541 25H580')}${title(590,30,'Data',v.text,15,'start')}
 ${line('M659 25H698',true)}${title(708,30,'Weight update',v.text,15,'start')}
 ${graphic('Mask',{x:26,y:52,width:70})}
 <rect x="26" y="52" width="70" height="52.5" fill="none" stroke="${v.own}"/>
 ${title(61,126,'Camera',v.text,16)}
 ${graphic('Quad',{x:61,y:188,scale:1.06})}${title(61,231,'Drone state',v.text,16)}
 ${line('M96 79H122')}${line('M92 189H122')}
 ${box(123,48,145,70,v.small)}${title(195.5,70,'Gate model',v.small)}
 <g transform="translate(123 72) scale(.96)">${graphic('GateTrace')}</g>
 ${box(123,156,145,70,v.medium)}${title(195.5,179,'Flight physics',v.medium)}
 <g transform="translate(123 181) scale(.96)">${graphic('Trajectory')}</g>
 ${path('M268 83H288V190H268')}${line('M288 136H311')}
 ${box(312,105,98,62,v.large,['Residual','actor'])}
 ${line('M331 167V218H269')}${title(319,239,'Rollout',v.muted,15)}
 ${line('M410 136H436')}${box(437,105,103,62,v.small,['Crossing','planner'])}
 ${line('M540 136H569')}${line('M488 167V209H565')}
 ${box(566,188,107,42,v.medium,['Pace net'])}
 ${line('M619 188V165')}${box(563,107,112,57,v.mint,['Control','limits'],12)}
 ${line('M669 136H695')}${trace}
 ${path('M20 257H820',v.line)}
 ${group(21,289,'B','Training the actor',v.large)}
 ${group(498,289,'C','Learning the pace',v.medium)}
 ${path('M476 280V481',v.line)}
 ${title(67,382,'Actor',v.text)}${title(67,403,'command',v.text,16)}
 ${path('M113 390H126M126 343V437')}${line('M126 343H145')}${line('M126 437H145')}
 ${box(146,312,149,62,v.own)}${title(220,335,'Flight model',v.own)}
 ${steps(167,349,7,v.own)}${title(220,394,'7 steps',v.muted,15)}
 ${box(146,406,149,62,v.small)}${title(220,429,'Paired flights',v.small)}
 ${steps(167,438,12,v.small)}${steps(167,450,12,v.own)}${title(220,487,'12 MuJoCo steps',v.muted,15)}
 ${line('M295 343H388V357')}${title(386,329,'Flight loss',v.text,16)}
 ${line('M295 437H388V422')}${title(385,460,'Cost slope',v.text,16)}
 ${box(332,358,113,63,v.mint,['Combine','gradients'])}
 ${line('M445 389H462V290H390V168',true)}
 ${title(563,328,'Same start',v.text)}
 ${box(499,347,127,39,v.small,['Hold pace'])}
 ${box(499,406,127,39,v.own,['Change tilt'])}
 ${title(563,471,'1.6 s per flight',v.muted,15)}
 ${path('M626 366H645V425H626')}${line('M645 396H665')}
 ${box(666,363,149,65,v.mint,['Difference','in return'],11)}
 ${title(740,455,'Huber loss',v.text,16)}
 ${line('M740 363V245H645V231',true)}
 </svg>`
}
async function draw(){
  const b=await chromium.launch(process.env.BROWSER_CHANNEL ? {channel:process.env.BROWSER_CHANNEL} : {})
  try{
    const page=await b.newPage({viewport:{width,height},deviceScaleFactor:3})
    for(const mode of ['light','dark']){
      const svg=sheet(mode)
      await page.setContent(`<!doctype html><html lang="en"><meta charset="utf-8"/><title>Crazyflie racing · Figure 1</title>
      <style>@page{size:840px 502px;margin:0}html,body{margin:0;padding:0}svg{display:block;print-color-adjust:exact}</style><body>${svg}</body></html>`)
      const issues=await page.evaluate(()=>{
        const errors=[]
        const labels=Array.from(document.querySelectorAll('text'),t=>[t.textContent,t.getBoundingClientRect()])
        for(const [label,r] of labels){
          if(r.left<2||r.right>838||r.bottom>501)errors.push(label)
          for(const [other,s] of labels)if(r!==s&&r.left<s.right&&s.left<r.right&&r.top<s.bottom-1&&s.top<r.bottom-1)errors.push([label,other])
        }
        for(const el of document.querySelectorAll('[marker-end]')){
          const id=el.getAttribute('marker-end').slice(5,-1)
          if(!document.getElementById(id)) errors.push(['marker',id])
        }
        return errors
      })
      assert.deepEqual(issues,[])
      if(mode==='dark'){
        fs.writeFileSync(path.join(target,'architecture.svg'),svg)
        await page.goto(require('node:url').pathToFileURL(path.join(target,'architecture.svg')).href)
        assert.equal(await page.locator('parsererror').count(),0)
        await page.screenshot({path:path.join(target,'architecture.png')})
      }else{
        const bytes=await page.pdf({printBackground:true,tagged:true,preferCSSPageSize:true,displayHeaderFooter:false})
        assert.equal((bytes.toString('latin1').match(/\/Type\s*\/Page\b/g)||[]).length,1)
        assert.equal((bytes.toString('latin1').match(/\/Subtype\s*\/Image\b/g)||[]).length,0)
        fs.writeFileSync(path.join(target,'architecture.pdf'),bytes)
      }
      console.log('Validated',mode,'panel bounds and arrow references')
    }
  }finally{await b.close()}
}
draw().catch(e=>{console.error(e);process.exitCode=1})
