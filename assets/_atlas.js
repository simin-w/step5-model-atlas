function nodeBox(n,cols){
  const c=cols||TOPCOL;
  const w = n.type==="add" ? 40 : c[n.col].w;
  const h = HGT[n.type]||62;
  const x = n.type==="add" ? c[1].x+(c[1].w-40)/2 : c[n.col].x;
  return {x,y:n.row*ROW_H,w,h};
}
function edgePath(a,b,kind,cols){
  const c=cols||TOPCOL, A1=nodeBox(a,c), B1=nodeBox(b,c);
  if(kind==="residual"){
    const ch=20, x1=A1.x, y1=A1.y+A1.h/2, y2=B1.y+B1.h/2, x2=B1.x;
    return "M"+x1+","+y1+" L"+ch+","+y1+" L"+ch+","+y2+" L"+x2+","+y2;
  }
  const acx=A1.x+A1.w/2, bcx=B1.x+B1.w/2;
  const ay=A1.y+A1.h/2, by=B1.y+B1.h/2;
  if(Math.abs(ay-by)<2){
    if(a.col===b.col) return "M"+acx+","+(A1.y+A1.h)+" L"+bcx+","+B1.y;
    const ltr=A1.x<B1.x;
    return "M"+(ltr?A1.x+A1.w:A1.x)+","+ay+" L"+(ltr?B1.x:B1.x+B1.w)+","+by;
  }
  if(a.col===b.col) return "M"+acx+","+(A1.y+A1.h)+" L"+bcx+","+B1.y;
  const ltr=A1.x<B1.x;
  const x1=ltr?A1.x+A1.w:A1.x;
  const ch=ltr?(A1.x+A1.w+16):(A1.x-16);
  const down=B1.y>A1.y;
  const yGap=down?(B1.y-13):(B1.y+B1.h+13);
  const yEnd=down?B1.y:(B1.y+B1.h);
  return "M"+x1+","+ay+" L"+ch+","+ay+" L"+ch+","+yGap+" L"+bcx+","+yGap+" L"+bcx+","+yEnd;
}function groupOf(idx){ return A.groups.find(g=>g.layers.includes(idx)); }
let tipEl=null;
function showTip(node,evt){
  if(!document.body) return;
  if(!tipEl){ tipEl=el("div","tip"); document.body.appendChild(tipEl); }
  const meta=Z.ops[node.id]||{t:node.title||node.id,d:""};
  const title = node.type==="tensor" ? node.title : (node.type==="weight" ? node.title : meta.t);
  const desc = node.type==="tensor" ? "张量："+node.shape : (node.type==="weight" ? "权重节点，点击查看完整键名与形状" : meta.d);
  tipEl.innerHTML="<div class='tip-t'>"+esc(title)+"</div>"
    + (node.f?"<div class='tip-f'>"+esc(node.f)+"</div>":"")
    + "<div class='tip-io'>"+esc(node.io||node.shape||"")+"</div>"
    + "<div class='tip-d'>"+esc(desc||"")+"</div>"
    + (node.type==="comp"?"<div class='tip-x'>"+Z.ui.drillHint+"</div>":"");
  tipEl.style.display="block";
  const r = evt&&evt.currentTarget&&evt.currentTarget.getBoundingClientRect ? evt.currentTarget.getBoundingClientRect() : null;
  if(r){ const w=340; let left=r.right+12;
    if(left+w>(window.innerWidth||1400)) left=Math.max(8,r.left-w-12);
    tipEl.style.left=(left+(window.scrollX||0))+"px"; tipEl.style.top=(r.top+(window.scrollY||0))+"px"; }
}
function hideTip(){ if(tipEl) tipEl.style.display="none"; }
function renderRail(){
  const side=el("div","card side");
  const h=el("div","side-h");
  const inp=el("input"); inp.placeholder=Z.ui.search; inp.value=state.q;
  inp.oninput=e=>{ state.q=e.target.value; renderAtlas(); };
  h.appendChild(inp);
  const tpw=el("div",""); tpw.style.display="flex"; tpw.style.gap="5px"; tpw.style.alignItems="center";
  tpw.appendChild(el("span","src",Z.ui.tp));
  [1,4,8].forEach(v=>{ const c=el("div","chip"+(state.tp===v?" on":""),"TP"+v); c.onclick=()=>{state.tp=v;renderAtlas();}; tpw.appendChild(c); });
  h.appendChild(tpw); h.appendChild(el("div","src",Z.groups.hint));
  side.appendChild(h);
  const list=el("div","layers"); const cur=groupOf(state.layer), q=state.q.toLowerCase();
  A.groups.forEach(g=>{
    const hit=!q||g.layers.some(i=>String(i)===q)||A.layers[g.rep].tensors.some(t=>t.name.toLowerCase().includes(q));
    if(!hit) return;
    const on=cur&&cur.id===g.id;
    const r=el("div","grow"+(on?" on":""));
    const top=el("div","grow-h");
    top.appendChild(el("i","dot "+(g.kind==="mtp"?"m":(g.attn==="full_attention"?"f":"s"))));
    top.appendChild(el("span","grow-t",Z.groupName(g)));
    top.appendChild(el("span","grow-n",g.count+" 层"));
    r.appendChild(top);
    r.appendChild(el("div","grow-s","rep L"+g.rep+" · "+g.tensors+"T · span "+g.rotarySpan+"/"+C.headDim));
    r.onclick=()=>{ state.layer=g.rep; state.op=null; state.stack=[]; renderAtlas(); };
    if(on){ const mem=el("div","members");
      g.layers.forEach(i=>{ const c=el("span","mchip"+(i===state.layer?" on":""),String(i));
        c.onclick=ev=>{ ev.stopPropagation(); state.layer=i; state.op=null; state.stack=[]; renderAtlas(); }; mem.appendChild(c); });
      r.appendChild(mem); }
    list.appendChild(r);
  });
  if(!list.children.length) list.appendChild(el("div","pad src",Z.ui.noresult));
  side.appendChild(list);
  return side;
}
const TYPELAB={tensor:"TENSOR",weight:"WEIGHT",op:"OP",comp:"点击展开",add:"",state:"STATE"};
function level(){ return state.stack.length?state.stack[state.stack.length-1]:null; }
function labelOf(id){ return (Z.ops[id]||{t:id}).t; }
function renderGraph(L){
  const lv=level(), g=buildTopo(L,state.tp,lv), cols=g.cols;
  const W=cols[cols.length-1].x+cols[cols.length-1].w+8, H=g.rows*ROW_H+8;
  const box=el("div","graph"); box.style.width=W+"px"; box.style.height=H+"px";
  const NS="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(NS,"svg");
  svg.setAttribute("class","edges"); svg.setAttribute("width",W); svg.setAttribute("height",H);
  const defs=document.createElementNS(NS,"defs");
  [["main","#7dd3a0"],["residual","#6b7d90"],["branch","#a78bfa"],["state","#60a5fa"],["weight","#f0b429"]].forEach(([k,c])=>{
    const m=document.createElementNS(NS,"marker");
    m.setAttribute("id","ar-"+k); m.setAttribute("viewBox","0 0 8 8"); m.setAttribute("refX","7"); m.setAttribute("refY","4");
    m.setAttribute("markerWidth","6"); m.setAttribute("markerHeight","6"); m.setAttribute("orient","auto");
    const p=document.createElementNS(NS,"path"); p.setAttribute("d","M0,1 L7,4 L0,7 z"); p.setAttribute("fill",c);
    m.appendChild(p); defs.appendChild(m);
  });
  svg.appendChild(defs);
  const byId={}; g.nodes.forEach(n=>byId[n.id]=n);
  g.edges.forEach(e=>{
    const a=byId[e.a], b=byId[e.b]; if(!a||!b) return;
    const p=document.createElementNS(NS,"path");
    p.setAttribute("d",edgePath(a,b,e.kind,cols));
    const sel=state.op;
    p.setAttribute("class","edge "+e.kind+((sel&&(sel===e.a||sel===e.b))?" on":""));
    p.setAttribute("marker-end","url(#ar-"+e.kind+")");
    svg.appendChild(p);
  });
  box.appendChild(svg);
  g.nodes.forEach(n=>{
    const b=nodeBox(n,cols);
    const d=el("div","gn "+n.type+" c-"+n.cat+((state.op===n.id||(n.parent&&state.op===n.parent))?" on":""));
    d.style.left=b.x+"px"; d.style.top=b.y+"px"; d.style.width=b.w+"px"; d.style.height=b.h+"px";
    if(n.type==="add"){ d.textContent="+"; }
    else {
      const lab=n.type==="op"?("OP · "+String(n.cat).toUpperCase()):TYPELAB[n.type];
      if(lab) d.appendChild(el("div","gn-lab",lab));
      d.appendChild(el("div","gn-t",esc(n.type==="tensor"||n.type==="weight"?n.title:labelOf(n.id))));
      const sub=n.type==="weight"?n.sym:(n.sym||n.io||"");
      if(sub) d.appendChild(el("div","gn-s",esc(sub)));
      if(n.type==="comp") d.appendChild(el("span","gn-x","⊕"));
    }
    d.onclick=()=>{ if(n.type==="comp"){ state.stack.push(n.id); state.op=null; state.detail=true; }
      else { state.op=n.parent||n.id; state.detail=true; } renderAtlas(); };
    d.onmouseenter=ev=>showTip(n,ev); d.onmouseleave=hideTip;
    box.appendChild(d);
  });
  const wrap=el("div","card gwrap");
  const bar=el("div","crumb");
  const root=el("span","crumb-i","架构类 · "+Z.groupName(groupOf(L.idx)));
  root.onclick=()=>{ state.stack=[]; state.op=null; renderAtlas(); };
  bar.appendChild(root);
  state.stack.forEach((id,i)=>{
    bar.appendChild(el("span","crumb-sep","›"));
    const c=el("span","crumb-i"+(i===state.stack.length-1?" on":""),labelOf(id));
    c.onclick=()=>{ state.stack=state.stack.slice(0,i+1); state.op=null; renderAtlas(); };
    bar.appendChild(c);
  });
  if(state.stack.length){
    const back=el("button","btn","← "+Z.ui.back);
    back.onclick=()=>{ state.op=state.stack.pop(); state.detail=true; renderAtlas(); };
    bar.appendChild(back);
  } else bar.appendChild(el("span","crumb-h",Z.ui.drillHint));
  if(!state.detail){ const o=el("button","btn","显示详情"); o.onclick=()=>{ state.detail=true; renderAtlas(); }; bar.appendChild(o); }
  wrap.appendChild(bar);
  const lg=el("div","legend2");
  [["tensor","TENSOR"],["weight","WEIGHT"],["op","OPERATOR"],["comp","可展开"],["residual","残差旁路"]].forEach(([k,t])=>{
    lg.appendChild(el("span",null,"<i class='lg2 "+k+"'></i>"+t));
  });
  wrap.appendChild(lg);
  wrap.appendChild(box);
  return wrap;
}
const SYM={4096:"H",12288:"Nq*D",768:"Nkv*D",192:"D",352:"E",1536:"Ei",13824:"I",128896:"V",256:"P",64:"Nq",16:"Ni",4:"Nkv",8192:"2H"};
function symShape(t){
  if(/weight_scale_inv$/.test(t.name)) return t.shape.map((d,i)=> i===0?"E":(d===12?"Ei/128":"H/128"));
  return t.shape.map(d=>SYM[d]||String(d));
}
function prod(a){ return a.reduce((x,y)=>x*y,1); }
function bindCard(label,name,sym,act,from,extra){
  const c=el("div","bind");
  c.appendChild(el("div","bind-l",label));
  c.appendChild(el("div","bind-n",esc(name)));
  [["符号",sym],["实际",act]].forEach(([k,v])=>{ const r=el("div","bind-r");
    r.appendChild(el("span","bind-k",k)); r.appendChild(el("span","bind-v",esc(v))); c.appendChild(r); });
  const f=el("div","bind-f"); f.appendChild(el("span","bind-k","来自")); f.appendChild(el("span","",esc(from))); c.appendChild(f);
  if(extra) c.appendChild(el("div","bind-f",esc(extra)));
  return c;
}
function renderDetail(L){
  const lv=level(), topo=buildTopo(L,state.tp,lv);
  const node=topo.nodes.find(n=>n.id===state.op)||topo.nodes.find(n=>n.type==="op")||topo.nodes[0];
  const d=el("div","card detail");
  const head=el("div","det-h");
  const trail=state.stack.map(labelOf).join(" › ");
  head.appendChild(el("div","det-b","L"+L.idx+" · "+String(node.cat).toUpperCase()+(trail?" · "+trail:"")));
  const close=el("div","det-x","×"); close.title="关闭详情";
  close.onclick=()=>{ state.detail=false; state.op=null; renderAtlas(); };
  head.appendChild(close);
  head.appendChild(el("h3",null,node.type==="tensor"?node.title:labelOf(node.id)));
  d.appendChild(head);
  const tabs=el("div","dtabs");
  [["io","I/O + 权重"],["math","公式"],["code","代码"]].forEach(([k,t])=>{
    const b=el("div","dtab"+(state.tab===k?" on":""),t);
    b.onclick=()=>{ state.tab=k; renderAtlas(); }; tabs.appendChild(b);
  });
  d.appendChild(tabs);
  const body=el("div","det-b2");
  const ts=L.tensors.filter(t=>(node.keys||[]).some(re=>re.test(t.name)));
  if(state.tab==="io"){
    const ins=topo.edges.filter(e=>e.b===node.id);
    body.appendChild(el("div","bh","INPUT BINDINGS · "+(ins.length+ts.length+(node.ext||[]).length)+" 路输入"));
    ins.forEach(e=>{ const s=topo.nodes.find(n=>n.id===e.a); if(!s) return;
      const nm=s.type==="tensor"?s.title:labelOf(s.id);
      body.appendChild(bindCard(e.kind==="residual"?"残差旁路":(e.kind==="weight"?"权重支路":"上游张量"),nm,s.sym||"-",s.act||s.sym||"-",
        e.kind==="residual"?"本层输入的残差流":"图中紧邻的上游节点"));
    });
    ts.forEach(t=>body.appendChild(bindCard("权重输入",t.name,t.dtype+" · ["+symShape(t).join(", ")+"]",t.dtype+" · "+shp(t.shape),
      t.src==="header"?("checkpoint · "+t.file):"按已验证模板推导",fmt(prod(t.shape))+" parameters")));
    (node.ext||[]).forEach(([nm,sh,desc])=>body.appendChild(bindCard("外部输入 / 元数据",nm,sh,sh,desc)));
    if(!ins.length&&!ts.length&&!(node.ext||[]).length) body.appendChild(el("div","src","— 无输入绑定 —"));
    const outs=topo.edges.filter(e=>e.a===node.id);
    body.appendChild(el("div","bh","OUTPUT BINDING · "+Math.max(1,outs.length)+" 路产物"));
    if(outs.length) outs.forEach(e=>{ const s=topo.nodes.find(n=>n.id===e.b); if(!s) return;
      body.appendChild(bindCard("计算产物",s.type==="tensor"?s.title:labelOf(s.id),node.sym||"-",node.act||node.sym||"-","流向下游节点")); });
    else body.appendChild(bindCard("计算产物",labelOf(node.id),node.sym||"-",node.act||node.sym||"-","本层输出"));
  } else if(state.tab==="math"){
    body.appendChild(el("div","bh","数学定义"));
    body.appendChild(el("div","math",esc(node.f||"—")));
    if(node.math) body.appendChild(el("pre","mathblock",esc(node.math)));
    body.appendChild(el("div","op-d",(Z.ops[node.id]||{}).d||""));
    if(node.sym){ body.appendChild(el("div","bh","形状"));
      body.appendChild(bindCard("符号 / 实际",labelOf(node.id),node.sym,node.act||node.sym,"T=本步 query token 总数(Σ seq_lens)；N/Nkv=本 rank Q/KV 头数；D=head_dim；H=hidden")); }
    body.appendChild(el("div","bh","本层参数"));
    const rows=[["层类型",Z.kinds[L.kind]],["注意力",Z.attnKind[L.attn]],["RoPE 跨度",L.rotarySpan+" / "+C.headDim],["rope theta",String(L.ropeTheta)]];
    if(L.window) rows.push(["滑动窗口",String(L.window)]);
    if(L.expertDtype) rows.push(["专家精度",L.expertDtype]);
    if(L.sparse) rows.push(["每 query 最多 key",String(A.sparse.topk*A.sparse.region_block_size+A.sparse.region_block_size)]);
    rows.forEach(([k,v])=>{ const r=el("div","kv"); r.appendChild(el("div","nm",k)); r.appendChild(el("div","sp",esc(v))); body.appendChild(r); });
  } else {
    if(node.ref) body.appendChild(el("div","kv")).appendChild(el("div","nm",esc(node.ref)));
    if(node.va) body.appendChild(el("div","kv")).appendChild(el("div","nm","vllm-ascend: "+esc(node.va)));
    const snips=codeFor(node.id);
    if(!snips.length) body.appendChild(el("div","src","— 该节点暂无代码片段 —"));
    snips.forEach(s=>{ const box=el("div","codebox"); const hd=el("div","code-h");
      hd.appendChild(el("span","cbadge "+(s.src==="reference"?"ref":"va"),s.src==="reference"?Z.ui.codeRef:Z.ui.codeVa));
      hd.appendChild(el("span","code-p",esc(s.path)+":"+s.a+"-"+s.b));
      box.appendChild(hd); box.appendChild(el("pre","code",esc(s.code))); body.appendChild(box); });
  }
  d.appendChild(body);
  return d;
}
function renderAtlas(){
  const L=A.layers[state.layer], g=groupOf(state.layer);
  const v=$("#view"); v.innerHTML="";
  const grid=el("div","grid"+(state.detail?"":" nodetail"));
  grid.appendChild(renderRail());
  const mid=el("div","");
  const head=el("div","lhead");
  head.appendChild(el("h2",null,Z.groupName(g)));
  head.appendChild(el("span","pill cy",g.count+" "+Z.groups.same));
  head.appendChild(el("span","pill","rep L"+g.rep));
  if(g.window) head.appendChild(el("span","pill","window "+g.window));
  head.appendChild(el("span","pill","rope "+g.rotarySpan+"/"+C.headDim));
  if(g.expertDtype) head.appendChild(el("span","pill "+(g.expertDtype==="FP8"?"am":""),"experts "+g.expertDtype));
  head.appendChild(el("span","pill "+(L.verified?"gr":""),L.verified?Z.ui.verified:Z.ui.derived));
  mid.appendChild(head);
  mid.appendChild(renderGraph(L));
  grid.appendChild(mid);
  if(state.detail) grid.appendChild(renderDetail(L));
  v.appendChild(grid);
}


