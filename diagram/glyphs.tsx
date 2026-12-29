import React from "react";
import type tape from "./crazyflie-optics.json";
type Shot = (typeof tape.frames)[number];
const ink="var(--strong)", muted="var(--muted)", wire="var(--flow)", rule="var(--rule)";
const blue="var(--chart-small)", vermilion="var(--chart-own)", violet="var(--chart-large)", gold="var(--chart-medium)", mint="var(--mint)";
const labels=["#121518","#fa5017","#00a3ae","#f9ae18","#296de0","#e4383a","#1ca666","#8e50dc","#fb6612"];
function Mask({r,x=0,y=0,width=112}:{r:Shot;x?:number;y?:number;width?:number}){
  const paths=labels.map(()=>"");
  let pos=0;
  for(const code of r.camera){
    const label=code%10;
    let n=Math.floor(code/10);
    while(n){
      const col=pos%112, row=Math.floor(pos/112), size=Math.min(112-col,n);
      if(label) paths[label]+="M"+col+" "+row+"h"+size+"v1h-"+size+"Z";
      pos+=size;
      n-=size;
    }
  }
  return <g data-mask={r.tick} transform={"translate("+x+" "+y+") scale("+width/112+")"} shapeRendering="crispEdges" aria-hidden="true">
    <rect width="112" height="84" fill={labels[0]}/>
    {paths.map((d,k)=>d&&<path key={k} d={d} fill={labels[k]}/>)}
  </g>
}

function Quad({x,y,scale=1}:{x:number;y:number;scale?:number}){
  return <g transform={"translate("+x+" "+y+") scale("+scale+")"} stroke={ink} fill="var(--bg)" strokeWidth={1.4} aria-hidden="true">
    <path d="M-13-13L13 13M-13 13L13-13" strokeWidth={3.6}/>
    <rect x={-7} y={-10} width={14} height={20} fill="#20222b"/>
    <path d="M-5-5H5V7H-5Z" fill="#ffc160"/>
    {[-1,1].flatMap(a=>[-1,1].map(b=><g key={a+","+b} transform={"translate("+a*13+" "+b*13+")"}>
      <circle r={10}/>
      <path d="M-8 0H8" transform={"rotate("+(a*b>0?30:125)+")"} strokeWidth={2.6}/>
      <circle r="1.8" fill={ink}/>
    </g>))}
  </g>
}

function GateTrace({r}:{r:Shot}){
  return <g aria-hidden="true">
    {[r.first,r.second].map((p,i)=>{
      const shift=p.now&&p.center?[p.center[1]-p.now[1],p.center[2]-p.now[2]]:null;
      // Both circles are drawn at the same scale. Each pair is centered
      // separately, so a long prediction stays inside its own column.
      const k=shift?Math.min(19,57/(1.5+Math.abs(shift[0])),38/(1.5+Math.abs(shift[1]))):19;
      const dx=(shift?.[0]??0)*k/2,dy=(shift?.[1]??0)*k/2;
      return <g key={i} transform={"translate("+(40+70*i)+" 23)"}>
        {shift?<><circle r={k*.75} cx={dx} cy={dy} fill="none" stroke={vermilion} strokeWidth="1.25"/>
          <circle cx={dx} cy={dy} fill={vermilion} r="2"/>
          <circle r={k*.75} cx={-dx} cy={-dy} fill="none" stroke={blue} strokeWidth="1.4" strokeDasharray="4 2"/>
          <circle cx={-dx} cy={-dy} fill={blue} r="2"/></>:<text y="4" fill={muted}>–</text>}
      </g>
    })}
  </g>
}

function Trajectory({r}:{r:Shot}){
  const x0=r.forecast[0][0], y0=r.forecast[0][1];
  const k=Math.min(17,108/Math.max(.1,...r.forecast.map(p=>Math.abs(p[0]-x0))),
    15/Math.max(.1,...r.forecast.map(p=>Math.abs(p[1]-y0))));
  const x=(v:number)=>22+(v-x0)*k, y=(v:number)=>24-(v-y0)*k;
  return <g aria-hidden="true" data-preview="path">
    <polyline points={r.forecast.map(p=>x(p[0])+","+y(p[1])).join(" ")} stroke={gold} strokeWidth=".9" fill="none"/>
    {r.forecast.map(([u,v],i)=><circle key={i} cx={x(u)} cy={y(v)} r={1.9} fill={gold}/>)}
    <Quad x={22} y={24} scale={.42}/>
  </g>
}
