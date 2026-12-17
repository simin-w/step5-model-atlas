class E {
  constructor(tag){ this.tagName=(tag||"div").toUpperCase(); this.children=[]; this.className=""; this.dataset={}; this.style={}; this._html=""; this._text=""; this.id="";
    this.classList={ toggle:(c,on)=>{ const s=new Set(this.className.split(/\s+/).filter(Boolean)); if(on)s.add(c); else s.delete(c); this.className=[...s].join(" "); }, add:c=>this.classList.toggle(c,true) }; }
  set innerHTML(v){ this._html=v; this.children=[]; }
  get innerHTML(){ return this._html; }
  set textContent(v){ this._text=v; }
  get textContent(){ return this._text; }
  appendChild(c){ this.children.push(c); return c; }
  addEventListener(){}
  setAttribute(k,v){ this[k]=v; }
  querySelector(s){ return find(this,s)[0]||null; }
  querySelectorAll(s){ return find(this,s); }
}
function walk(n,out){ for(const c of n.children){ out.push(c); walk(c,out); } return out; }
function find(root,sel){ const all=walk(root,[]);
  if(sel.startsWith("#")) return all.filter(n=>n.id===sel.slice(1));
  if(sel.startsWith(".")) return all.filter(n=>n.className.split(/\s+/).includes(sel.slice(1)));
  return all.filter(n=>n.tagName===sel.toUpperCase()); }
const root=new E("body"); const ids={};
for(const id of ["tagline","badges","tabs","view"]){ const n=new E("div"); n.id=id; root.appendChild(n); ids[id]=n; }
global.document={ createElement:t=>new E(t), createElementNS:(ns,t)=>new E(t), body:root,
  querySelector:s=>find(root,s)[0]||null, querySelectorAll:s=>find(root,s), addEventListener(){} };
global.window={ scrollTo(){}, innerWidth:1600, scrollX:0, scrollY:0 };
const fs=require("fs"), path=require("path");
const base=path.join(__dirname,"assets");
for(const f of ["data.js","zh.js","code.js","app.js"]) eval(fs.readFileSync(path.join(base,f),"utf8"));
const api=window.__atlas;
if(!api) throw new Error("boot failed");
for(const v of Object.keys(window.ZH.nav)){ api.setView(v); const n=walk(ids.view,[]).length;
  console.log("view",v.padEnd(10),"nodes",n); if(n<5) throw new Error("view too small: "+v); }
for(const L of api.A.layers){ api.state.layer=L.idx; api.state.op=null; api.state.stack=[]; api.setView("atlas"); }
console.log("95 layers rendered");
for(const tp of [1,4,8]){ api.state.tp=tp; api.state.layer=11; api.setView("atlas"); }
api.state.tp=4;
for(const tab of ["io","math","code"]){ api.state.tab=tab; api.setView("atlas");
  const n=walk(ids.view,[]).length; console.log("tab",tab,"nodes",n); if(n<50) throw new Error("tab render too small"); }
api.state.tab="io";
let orphan=0,dbl=0;
for(const L of api.A.layers){ const ops=api.opsFor(L,4); const seen=new Map();
  for(const o of ops) for(const t of api.tensorsFor(L,o)) seen.set(t.name,(seen.get(t.name)||0)+1);
  orphan+=L.tensors.filter(t=>!seen.has(t.name)).length;
  dbl+=[...seen.values()].filter(v=>v>1).length; }
console.log("tensor coverage: orphan",orphan,"double",dbl);
if(orphan||dbl) throw new Error("coverage broken");
console.log("RENDER OK");
const SRC=["t_in","t_x","t_o","mtp_fuse"], SINK=["t_out","t_y","t_idx","out_q","out_k","out_v","sub_out","mtp_head"];
function checkBoxes(t){ const m={}; t.nodes.forEach(n=>m[n.id]=window.__nodeBox(n,t.cols)); return m; }
function segs(d){ const p=d.split(/[ML]/).filter(Boolean).map(s=>s.trim().split(",").map(Number)); const o=[]; for(let i=0;i<p.length-1;i++)o.push([p[i],p[i+1]]); return o; }
function checkTopo(tag,t){
  const ids=t.nodes.map(n=>n.id);
  const dup=ids.filter((x,i)=>ids.indexOf(x)!==i);
  const bx=checkBoxes(t); const keys=t.nodes.map(n=>bx[n.id].x+":"+bx[n.id].y+":"+bx[n.id].w);
  const overlap=keys.filter((x,i)=>keys.indexOf(x)!==i);
  const inset=new Set(t.edges.map(e=>e.b)), outset=new Set(t.edges.map(e=>e.a));
  const noIn=t.nodes.filter(n=>n.type!=="weight"&&!SRC.includes(n.id)&&!inset.has(n.id)).map(n=>n.id);
  const noOut=t.nodes.filter(n=>!SINK.includes(n.id)&&!outset.has(n.id)).map(n=>n.id);
  const bad=t.edges.filter(e=>!ids.includes(e.a)||!ids.includes(e.b));
  let cross=0; const by={}; t.nodes.forEach(n=>by[n.id]=n);
  for(const e of t.edges){
    const path=window.__edgePath(by[e.a],by[e.b],e.kind,t.cols);
    for(const [p,q] of segs(path)) for(const id in bx){
      if(id===e.a||id===e.b) continue;
      const r=bx[id], x0=r.x+3,x1=r.x+r.w-3,y0=r.y+3,y1=r.y+r.h-3;
      let hit=false;
      if(Math.abs(p[1]-q[1])<0.01){ const y=p[1],a=Math.min(p[0],q[0]),b=Math.max(p[0],q[0]); hit=y>y0&&y<y1&&b>x0&&a<x1; }
      else { const x=p[0],a=Math.min(p[1],q[1]),b=Math.max(p[1],q[1]); hit=x>x0&&x<x1&&b>y0&&a<y1; }
      if(hit){ cross++; console.log("  CROSS",tag,e.a,"->",e.b,"through",id); }
    }
  }
  console.log(tag.padEnd(16),"nodes",t.nodes.length,"edges",t.edges.length,"dup",dup.length,"overlap",overlap.length,
    "noIn",noIn.join(",")||"-","noOut",noOut.join(",")||"-","bad",bad.length,"cross",cross);
  if(dup.length||overlap.length||noIn.length||noOut.length||bad.length||cross) throw new Error("topology/geometry problem: "+tag);
}
console.log("--- top level ---");
for(const g of api.A.groups) checkTopo("group"+g.id, api.buildTopo(api.A.layers[g.rep],4,null));
console.log("--- drill ---");
for(const [d,li] of [["attn_sub",3],["ffn_sub",4],["qkv_rope",3],["dsa_indexer",3],["gate_o",4],["moe_block",4]]){
  api.state.layer=li; api.state.stack=[d]; api.state.op=null; api.setView("atlas");
  checkTopo(d, api.buildTopo(api.A.layers[li],4,d));
}
api.state.stack=[];
console.log("ALL CHECKS PASSED");


console.log("--- quant sources ---");
for(const s of ["official","ascend"]){ api.state.quantSrc=s; api.setView("quant");
  const n=walk(ids.view,[]).length; const heat=find(ids.view,".hc").length;
  console.log(s.padEnd(9),"nodes",n,"heatcells",heat);
  if(heat<95) throw new Error("heatmap incomplete for "+s); }
const q=api.A.quant;
console.log("official",q.fp8Layers.length,q.officialRange,"| ascend",q.ascendFp8Layers.length,q.ascendRange,"| identical:",q.sameRange);
console.log("QUANT OK");
