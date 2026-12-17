(function(){
const A = window.ATLAS, Z = window.ZH, C = A.cfg;
const $ = (s,r)=> (r||document).querySelector(s);
const el = (tag,cls,html)=>{const n=document.createElement(tag); if(cls)n.className=cls; if(html!=null)n.innerHTML=html; return n;};
const esc = s => String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const fmt = n => n.toLocaleString("en-US");
const shp = a => "[" + a.join(", ") + "]";
const state = { view:"atlas", layer:3, op:null, tp:4, filter:"all", q:"", drill:null, tab:"io" };
function local(tp){
  const qh=C.heads/tp, kvh=Math.max(1,C.kvGroups/tp), ih=Math.max(1,C.experts/tp);
  return { qh,kvh,q:qh*C.headDim,kv:kvh*C.headDim,g:qh,idx:Math.max(1,16/tp),experts:ih,inter:C.inter/tp };
}
const K = {
  input_norm:[/\.input_layernorm\./], post_norm:[/post_attention_layernorm\./],
  q_proj:[/self_attn\.q_proj\./], k_proj:[/self_attn\.k_proj\./], v_proj:[/self_attn\.v_proj\./],
  q_norm:[/self_attn\.q_norm\./], k_norm:[/self_attn\.k_norm\./],
  idx_q:[/sparse_indexer_q\.weight$/], idx_k:[/sparse_indexer_k\.weight$/],
  idx_z:[/sparse_indexer_z\.weight$/], idx_w:[/sparse_indexer_w\.weight$/],
  idx_qnorm:[/sparse_indexer_q_norm\./], idx_knorm:[/sparse_indexer_k_norm\./], score:[/ssmax_s$/],
  gate_proj:[/self_attn\.g_proj\./], o_proj:[/self_attn\.o_proj\./],
  router:[/moe\.(gate\.weight|router_bias)/], experts:[/moe\.(gate|up|down)_proj\./],
  shared:[/share_expert\./], dense_mlp:[/\.mlp\./],
  mtp_fuse:[/\.(enorm|hnorm|eh_proj)\./], mtp_head:[/shared_head\./]
};
const REF = {
  input_norm:"inference/model.py:970 Step5RMSNorm.forward",
  q_proj:"inference/model.py:1591 Step5Attention._project",
  k_proj:"inference/model.py:1591 Step5Attention._project",
  v_proj:"inference/model.py:1591 Step5Attention._project",
  q_norm:"inference/kernel.py:3184 fused_qknorm_rope",
  k_norm:"inference/kernel.py:3184 fused_qknorm_rope",
  rope_apply:"inference/model.py:1551 _apply_rope",
  idx_q:"inference/kernel.py:1953 Step5SparseIndexer.project",
  idx_k:"inference/kernel.py:1953 Step5SparseIndexer.project",
  idx_z:"inference/kernel.py:1953 Step5SparseIndexer.project",
  idx_w:"inference/kernel.py:1953 Step5SparseIndexer.project",
  idx_qnorm:"inference/kernel.py:220 indexer_norm_rope",
  idx_knorm:"inference/kernel.py:220 indexer_norm_rope",
  summary:"inference/kernel.py:2046 update_summaries_decode",
  score:"inference/kernel.py:518 indexer_logits",
  topk:"inference/kernel.py:852 region_topk_pack",
  sparse_attn:"inference/kernel.py:1673 sparse_attention_decode",
  sliding_attn:"inference/model.py:1741 _sliding_attention",
  kv_cache:"inference/model.py:1018 Step5Cache",
  gate_proj:"inference/model.py:1627 _gate_and_project",
  gate_apply:"inference/model.py:1627 _gate_and_project",
  o_proj:"inference/model.py:1627 _gate_and_project",
  add_attn:"inference/model.py:2125 Step5DecoderLayer.forward",
  post_norm:"inference/model.py:2125 Step5DecoderLayer.forward",
  router:"inference/model.py:2020 Step5MoE.route",
  experts:"inference/model.py:2032 Step5MoE.forward",
  shared:"inference/model.py:2113 _feed_forward",
  merge_ff:"inference/model.py:2113 _feed_forward",
  dense_mlp:"inference/model.py:1874 Step5MLP.forward",
  mtp_fuse:"checkpoint: enorm / hnorm / eh_proj",
  mtp_head:"checkpoint: transformer.shared_head.*"
};
const VA = {
  input_norm:"ops/triton/step5/fused_add_rms_norm.py", post_norm:"ops/triton/step5/fused_add_rms_norm.py",
  add_attn:"ops/triton/step5/fused_add_rms_norm.py", merge_ff:"ops/triton/step5/fused_add_rms_norm.py",
  q_proj:"models/step5/model.py:548 DSAAttention.forward", k_proj:"models/step5/model.py:548",
  v_proj:"models/step5/model.py:548", q_norm:"ops/triton/step5/fused_qknorm_rope.py",
  k_norm:"ops/triton/step5/fused_qknorm_rope.py", rope_apply:"ops/triton/step5/fused_qknorm_rope.py",
  idx_q:"models/step5/sparse_attention.py", idx_k:"models/step5/sparse_attention.py",
  idx_z:"models/step5/sparse_attention.py", idx_w:"models/step5/sparse_attention.py",
  idx_qnorm:"ops/triton/step5/indexer_qkz_norm_rope.py", idx_knorm:"ops/triton/step5/indexer_qkz_norm_rope.py",
  summary:"ops/triton/step5/summary_update.py", score:"models/step5/ops/indexer_region_score.py",
  topk:"models/step5/ops/indexer_region_score.py",
  sparse_attn:"models/step5/ops/generic_block_sparse_attention.py",
  sliding_attn:"attention/flash_attention_v3.py", kv_cache:"models/step5/cache_config.py",
  gate_proj:"ops/triton/step5/gated_scale.py", gate_apply:"ops/triton/step5/gated_scale.py",
  o_proj:"ops/triton/step5/gated_scale.py", router:"models/step5/model.py:859 AscendStep5MoE",
  experts:"models/step5/model.py:859 AscendStep5MoE", shared:"models/step5/model.py:859",
  dense_mlp:"models/step5/model.py", mtp_fuse:"models/step5/mtp.py", mtp_head:"models/step5/mtp.py"
};
const CODEALIAS = { qkv_rope:"qk_rope", dsa_indexer:"idx_proj", moe_block:"moe_block", gate_o:"gate_o",
  idx_q:"idx_proj", idx_k:"idx_proj", idx_z:"idx_proj", idx_w:"idx_proj",
  idx_qnorm:"idx_norm", idx_knorm:"idx_norm", out_q:"q_proj", out_k:"k_proj", out_v:"v_proj" };
function codeFor(id){ return (window.CODE||{})[CODEALIAS[id]||id] || []; }
const COMPOSITE = {
  qkv_rope: ["q_proj","k_proj","v_proj","q_norm","k_norm","rope_apply"],
  dsa_indexer: ["idx_q","idx_k","idx_z","idx_w","idx_qnorm","idx_knorm","summary","score","topk"],
  gate_o: ["gate_proj","gate_apply","o_proj"],
  moe_block: ["router","experts","shared"]
};
function leafDefs(L,tp){
  const p=local(tp), S=A.sparse, D={};
  const put=(id,cat,f,io)=>{ D[id]={id,cat,f,io,keys:K[id]||[],ref:REF[id]||"",va:VA[id]||""}; };
  put("res_in","res","r : fp32 residual in","[M,"+C.hidden+"] fp32");
  put("res_out","res","r'' -> next layer","[M,"+C.hidden+"] fp32");
  put("sub_in","res","来自上游","-");
  put("sub_out","res","回到上层","-");
  put("out_q","res","rotated Q","[M,"+p.qh+","+C.headDim+"]");
  put("out_k","res","rotated K","[M,"+p.kvh+","+C.headDim+"]");
  put("out_v","res","raw V","[M,"+p.kvh+","+C.headDim+"]");
  if(L.kind==="mtp") put("mtp_fuse","mtp","h = eh_proj(concat(enorm(e), hnorm(h)))","[M,"+C.hidden+"] x2 -> [M,"+C.hidden+"]");
  put("input_norm","norm","y = x * rsqrt(mean(x^2)+eps) * w","[M,"+C.hidden+"] fp32 -> bf16");
  put("q_proj","proj","q = x Wq^T","[M,"+C.hidden+"] -> [M,"+p.q+"]");
  put("k_proj","proj","k = x Wk^T","[M,"+C.hidden+"] -> [M,"+p.kv+"]");
  put("v_proj","proj","v = x Wv^T","[M,"+C.hidden+"] -> [M,"+p.kv+"]");
  put("q_norm","attn","q = rmsnorm(q) * wq","per head, axis="+C.headDim);
  put("k_norm","attn","k = rmsnorm(k) * wk","per head, axis="+C.headDim);
  put("rope_apply","attn","rope(q,k) span="+L.rotarySpan+" theta="+L.ropeTheta,"rotary "+L.rotarySpan+"/"+C.headDim);
  put("qkv_rope","proj","q/k/v = xW^T; q,k = rmsnorm; rope(span="+L.rotarySpan+")","[M,"+C.hidden+"] -> q[M,"+p.q+"] kv[M,"+p.kv+"]");
  if(L.sparse){
    put("idx_q","dsa","qi = x Wqi^T","[M,"+p.idx+","+S.proxy_dim+"]");
    put("idx_k","dsa","ki = x Wki^T","[M,"+S.proxy_dim+"] MQA");
    put("idx_z","dsa","zi = x Wzi^T","[M,"+S.proxy_dim+"]");
    put("idx_w","dsa","w = x Ww^T","[M,"+p.idx+"] fp32");
    put("idx_qnorm","dsa","qi = rmsnorm(qi); rope("+S.sparse_indexer_rope_dim+")","axis="+S.proxy_dim);
    put("idx_knorm","dsa","ki = layernorm(ki); rope("+S.sparse_indexer_rope_dim+")","axis="+S.proxy_dim+" + bias");
    put("summary","dsa","a=softmax_tokens(z); s_r=sum_t a_t*k_t","R=ceil(T/"+S.region_block_size+") -> [R,"+S.proxy_dim+"]");
    put("score","dsa","score=sum_h relu(qi_h . s_r)*w_h","["+C.kvGroups+"*M,R] fp32");
    put("topk","dsa","idx=topk(score,"+S.topk+")+current","["+C.kvGroups+"*M,"+S.topk+"]");
    put("dsa_indexer","dsa","project -> norm -> compress -> score -> top"+S.topk,"<= "+(S.topk*S.region_block_size+S.region_block_size)+" keys/query");
    put("sparse_attn","dsa","softmax(qk^T/sqrt("+C.headDim+"))v on selected regions","[M,"+p.qh+","+C.headDim+"]");
  } else {
    put("sliding_attn","attn","softmax(qk^T/sqrt("+C.headDim+"))v, window="+C.window,"<= "+C.window+" keys/query");
  }
  put("kv_cache","state",L.sparse?"write K/V + region summaries":"write K/V into ring buffer",L.sparse?"full length":"ring "+C.window);
  put("gate_proj","proj","g = x Wg^T","[M,"+p.g+"]");
  put("gate_apply","proj","o = o * bf16(sigmoid(g))","per head broadcast over "+C.headDim);
  put("o_proj","proj","y = o Wo^T","[M,"+p.q+"] -> [M,"+C.hidden+"] local");
  put("gate_o","proj","o=(o*sigmoid(xWg^T))Wo^T","[M,"+p.q+"] -> [M,"+C.hidden+"]");
  put("add_attn","norm","r = r + o.float()","[M,"+C.hidden+"] fp32");
  put("post_norm","norm","y = rmsnorm(r) * w","[M,"+C.hidden+"] fp32 -> bf16");
  if(L.moe){
    put("router","moe","p=sigmoid(xWg^T); i=topk(p+bias,"+C.topk+"); w=norm(p[i])*"+C.routerScale,"idx[M,"+C.topk+"] w[M,"+C.topk+"]");
    put("experts","moe","y=sum_j w_j*down_j(clamp_swiglu(gate_j,up_j))",p.experts+" experts/rank, inner "+C.expertInner);
    put("shared","moe","y=down(clamp_swiglu(gate(x),up(x)))","inner "+C.sharedInner+", all tokens");
    put("moe_block","moe","route top"+C.topk+" of "+C.experts+" + shared expert",p.experts+" experts/rank");
  } else {
    put("dense_mlp","moe","y=down(clamp_swiglu(gate(x),up(x)))","inner "+(L.kind==="mtp"?C.inter:p.inter));
  }
  put("merge_ff","norm","r = r + (routed + shared).float()","[M,"+C.hidden+"] fp32");
  if(L.kind==="mtp") put("mtp_head","mtp","logits = rmsnorm(h) Wout^T","[M,"+C.vocab+"]");
  Object.keys(COMPOSITE).forEach(cid=>{ if(D[cid]) D[cid].keys = COMPOSITE[cid].flatMap(k=>K[k]||[]); });
  return D;
}
function opsFor(L,tp,drill){
  const D=leafDefs(L,tp);
  const ids = drill ? subIds(drill) : topIds(L);
  return ids.map(id=>D[id]).filter(Boolean);
}
function topIds(L){
  const a=["res_in"];
  if(L.kind==="mtp") a.push("mtp_fuse");
  a.push("input_norm","qkv_rope");
  if(L.sparse) a.push("dsa_indexer","sparse_attn"); else a.push("sliding_attn");
  a.push("kv_cache","gate_o","add_attn","post_norm");
  a.push(L.moe?"moe_block":"dense_mlp");
  a.push("merge_ff","res_out");
  if(L.kind==="mtp") a.push("mtp_head");
  return a;
}
function subIds(drill){
  if(drill==="qkv_rope") return ["sub_in","q_proj","k_proj","v_proj","q_norm","k_norm","rope_apply","out_q","out_k","out_v"];
  if(drill==="dsa_indexer") return ["sub_in","idx_q","idx_k","idx_z","idx_w","idx_qnorm","idx_knorm","summary","score","topk","sub_out"];
  if(drill==="gate_o") return ["sub_in","gate_proj","gate_apply","o_proj","sub_out"];
  if(drill==="moe_block") return ["sub_in","router","experts","shared","sub_out"];
  return [];
}
function tensorsFor(L,op){ return L.tensors.filter(t=>op.keys.some(re=>re.test(t.name))); }
const TOPCOL=[{x:0,w:40},{x:74,w:300},{x:406,w:196},{x:634,w:230}];
const SUBCOL=[{x:0,w:236},{x:266,w:236},{x:532,w:236}];
const ROW_H=88;
const HGT={tensor:58,weight:56,op:62,comp:66,add:40,state:58};
function shortKey(names){
  if(!names.length) return "";
  const s=names[0].replace(/^model\.layers\.\d+\./,"").replace(/\.weight$/,"");
  return names.length>1 ? s+" +"+(names.length-1) : s;
}
function buildTopo(L,tp,drill){
  const D=leafDefs(L,tp), nodes=[], edges=[];
  const cols = drill?SUBCOL:TOPCOL;
  const push=(o)=>{ nodes.push(o); return o; };
  const op=(id,col,row,type)=>{ const d=D[id]; if(!d) return null;
    return push({id,type:type||(COMPOSITE[id]?"comp":"op"),cat:d.cat,col,row,keys:d.keys,f:d.f,io:d.io,ref:d.ref,va:d.va}); };
  const tensor=(id,row,title,shape,col)=>push({id,type:"tensor",cat:"tensor",col:col==null?1:col,row,title,shape,keys:[],f:"",io:shape,ref:"",va:""});
  const weight=(id,row,parent,col)=>{ const d=D[parent]; if(!d||!d.keys.length) return null;
    const names=(L.tensors.filter(t=>d.keys.some(re=>re.test(t.name)))).map(t=>t.name);
    if(!names.length) return null;
    return push({id,type:"weight",cat:"weight",col:col==null?2:col,row,title:shortKey(names),shape:names.length+" 个权重键",keys:d.keys,parent,f:d.f,io:d.io,ref:d.ref,va:d.va}); };
  const add=(id,row)=>push({id,type:"add",cat:"add",col:1,row,title:"+",shape:"fp32 residual add",keys:[],f:"r = r + branch",io:"[M,"+C.hidden+"] fp32",ref:REF.add_attn,va:VA.add_attn});
  const link=(a,b,kind)=>edges.push({a,b,kind:kind||"main"});
  if(drill){ return buildSub(L,D,drill,op,tensor,weight,link,nodes,edges); }
  let row=0;
  if(L.kind==="mtp"){ op("mtp_fuse",1,row,"op"); weight("w_fuse",row,"mtp_fuse"); link("mtp_fuse","t_in"); link("w_fuse","mtp_fuse","weight"); row++; }
  tensor("t_in",row,"X · hidden_states / residual stream","[M, "+C.hidden+"] fp32"); row++;
  op("input_norm",1,row); weight("w_in",row,"input_norm"); link("t_in","input_norm"); link("w_in","input_norm","weight"); row++;
  op("qkv_rope",1,row); weight("w_qkv",row,"qkv_rope"); link("input_norm","qkv_rope"); link("w_qkv","qkv_rope","weight");
  const attn=L.sparse?"sparse_attn":"sliding_attn";
  if(L.sparse){ op("dsa_indexer",3,row); link("input_norm","dsa_indexer","branch"); link("dsa_indexer",attn,"branch"); }
  row++;
  op(attn,1,row,"op"); op("kv_cache",3,row,"state"); link("qkv_rope",attn); link(attn,"kv_cache","state"); link("kv_cache",attn,"state"); row++;
  op("gate_o",1,row); weight("w_gate",row,"gate_o"); link(attn,"gate_o"); link("w_gate","gate_o","weight"); row++;
  add("add1",row); link("gate_o","add1"); link("t_in","add1","residual"); row++;
  tensor("t_mid",row,"U · updated residual stream","[M, "+C.hidden+"] fp32"); link("add1","t_mid"); row++;
  op("post_norm",1,row); weight("w_post",row,"post_norm"); link("t_mid","post_norm"); link("w_post","post_norm","weight"); row++;
  const ff=L.moe?"moe_block":"dense_mlp";
  op(ff,1,row); weight("w_ff",row,ff); link("post_norm",ff); link("w_ff",ff,"weight"); row++;
  add("add2",row); link(ff,"add2"); link("t_mid","add2","residual"); row++;
  tensor("t_out",row,"Y · layer output residual","[M, "+C.hidden+"] fp32"); link("add2","t_out"); row++;
  if(L.kind==="mtp"){ op("mtp_head",3,row,"op"); weight("w_head",row,"mtp_head",2); row++; link("t_out","mtp_head","branch"); link("w_head","mtp_head","weight"); }
  return {nodes,edges,rows:row,cols};
}
function buildSub(L,D,drill,op,tensor,weight,link,nodes,edges){
  if(drill==="qkv_rope"){
    tensor("t_x",0,"x · normalized hidden","[M, "+C.hidden+"]",1);
    op("q_proj",0,1,"op"); op("k_proj",1,1,"op"); op("v_proj",2,1,"op");
    op("q_norm",0,2,"op"); op("k_norm",1,2,"op");
    op("rope_apply",1,3,"op");
    tensor("out_q",4,"q · rotated","[M, "+C.heads/state.tp+", "+C.headDim+"]",0);
    tensor("out_k",4,"k · rotated","[M, "+Math.max(1,C.kvGroups/state.tp)+", "+C.headDim+"]",1);
    tensor("out_v",4,"v · raw","[M, "+Math.max(1,C.kvGroups/state.tp)+", "+C.headDim+"]",2);
    link("t_x","q_proj"); link("t_x","k_proj"); link("t_x","v_proj");
    link("q_proj","q_norm"); link("k_proj","k_norm");
    link("q_norm","rope_apply"); link("k_norm","rope_apply");
    link("rope_apply","out_q"); link("rope_apply","out_k"); link("v_proj","out_v");
    return {nodes,edges,rows:5,cols:SUBCOL};
  }
  if(drill==="dsa_indexer"){
    tensor("t_x",0,"x · normalized hidden","[M, "+C.hidden+"]",1);
    op("idx_q",0,1,"op"); op("idx_k",1,1,"op"); op("idx_z",2,1,"op");
    op("idx_qnorm",0,2,"op"); op("idx_knorm",1,2,"op");
    op("idx_w",0,3,"op"); op("summary",1,3,"op");
    op("score",1,4,"op"); op("topk",1,5,"op");
    tensor("t_idx",6,"selected region ids","["+C.kvGroups+"*M, "+A.sparse.topk+"]",1);
    link("t_x","idx_q"); link("t_x","idx_k"); link("t_x","idx_z");
    link("idx_q","idx_qnorm"); link("idx_k","idx_knorm");
    link("idx_knorm","summary"); link("idx_z","summary");
    link("t_x","idx_w","branch");
    link("idx_qnorm","score"); link("summary","score"); link("idx_w","score");
    link("score","topk"); link("topk","t_idx");
    return {nodes,edges,rows:7,cols:SUBCOL};
  }
  if(drill==="gate_o"){
    tensor("t_o",0,"o · attention output","[M, "+C.heads/state.tp*C.headDim+"]",1);
    op("gate_proj",2,0,"op"); op("gate_apply",1,1,"op"); op("o_proj",1,2,"op");
    tensor("t_y",3,"y · local projection","[M, "+C.hidden+"]",1);
    link("t_o","gate_proj","branch"); link("t_o","gate_apply"); link("gate_proj","gate_apply","branch");
    link("gate_apply","o_proj"); link("o_proj","t_y");
    return {nodes,edges,rows:4,cols:SUBCOL};
  }
  tensor("t_x",0,"x · post-attention normed","[M, "+C.hidden+"]",1);
  op("router",1,1,"op"); op("experts",1,2,"op"); op("shared",2,2,"op");
  tensor("t_y",3,"routed + shared","[M, "+C.hidden+"]",1);
  link("t_x","router"); link("router","experts"); link("t_x","shared","branch");
  link("experts","t_y"); link("shared","t_y","branch");
  return {nodes,edges,rows:4,cols:SUBCOL};
}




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
    r.onclick=()=>{ state.layer=g.rep; state.op=null; state.drill=null; renderAtlas(); };
    if(on){ const mem=el("div","members");
      g.layers.forEach(i=>{ const c=el("span","mchip"+(i===state.layer?" on":""),String(i));
        c.onclick=ev=>{ ev.stopPropagation(); state.layer=i; state.op=null; state.drill=null; renderAtlas(); }; mem.appendChild(c); });
      r.appendChild(mem); }
    list.appendChild(r);
  });
  if(!list.children.length) list.appendChild(el("div","pad src",Z.ui.noresult));
  side.appendChild(list);
  return side;
}
const TYPELAB={tensor:"TENSOR",weight:"WEIGHT",op:"OP",comp:"点击展开",add:"",state:"STATE"};
function renderGraph(L){
  const g=buildTopo(L,state.tp,state.drill), cols=g.cols;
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
    const meta=Z.ops[n.id]||{t:n.title||n.id,d:""};
    const d=el("div","gn "+n.type+" c-"+n.cat+(state.op===n.id||(n.parent&&state.op===n.parent)?" on":""));
    d.style.left=b.x+"px"; d.style.top=b.y+"px"; d.style.width=b.w+"px"; d.style.height=b.h+"px";
    if(n.type==="add"){ d.textContent="+"; }
    else {
      const lab = n.type==="op" ? ("OP · "+String(n.cat).toUpperCase()) : TYPELAB[n.type];
      if(lab) d.appendChild(el("div","gn-lab",lab));
      const title = (n.type==="tensor"||n.type==="weight") ? n.title : meta.t;
      d.appendChild(el("div","gn-t",esc(title)));
      const sub = n.type==="tensor" ? n.shape : (n.type==="weight" ? n.shape : (n.type==="comp" ? esc(n.io) : esc(n.io)));
      if(sub) d.appendChild(el("div","gn-s",sub));
      if(n.type==="comp"){ const x=el("span","gn-x","⊕"); d.appendChild(x); }
    }
    d.onclick=()=>{ if(n.type==="comp"){ state.drill=n.id; state.op=null; } else { state.op=n.parent||n.id; } renderAtlas(); };
    d.onmouseenter=ev=>showTip(n,ev); d.onmouseleave=hideTip;
    box.appendChild(d);
  });
  const wrap=el("div","card gwrap");
  const bar=el("div","crumb");
  const root=el("span","crumb-i","架构类 · "+Z.groupName(groupOf(L.idx)));
  root.onclick=()=>{ state.drill=null; state.op=null; renderAtlas(); };
  bar.appendChild(root);
  if(state.drill){
    bar.appendChild(el("span","crumb-sep","›"));
    bar.appendChild(el("span","crumb-i on",(Z.ops[state.drill]||{t:state.drill}).t));
    const back=el("button","btn","← "+Z.ui.back);
    back.onclick=()=>{ state.op=state.drill; state.drill=null; renderAtlas(); };
    bar.appendChild(back);
  } else bar.appendChild(el("span","crumb-h",Z.ui.drillHint));
  wrap.appendChild(bar);
  const lg=el("div","legend2");
  [["tensor","TENSOR"],["weight","WEIGHT"],["op","OPERATOR"],["comp","可展开"],["residual","残差旁路"],["state","运行时状态"]].forEach(([k,t])=>{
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
  const r1=el("div","bind-r"); r1.appendChild(el("span","bind-k","符号")); r1.appendChild(el("span","bind-v",esc(sym))); c.appendChild(r1);
  const r2=el("div","bind-r"); r2.appendChild(el("span","bind-k","实际")); r2.appendChild(el("span","bind-v",esc(act))); c.appendChild(r2);
  const r3=el("div","bind-f"); r3.appendChild(el("span","bind-k","来自")); r3.appendChild(el("span","",esc(from))); c.appendChild(r3);
  if(extra) c.appendChild(el("div","bind-f",esc(extra)));
  return c;
}
function renderDetail(L){
  const topo=buildTopo(L,state.tp,state.drill);
  const node=topo.nodes.find(n=>n.id===state.op)||topo.nodes.find(n=>n.type==="op")||topo.nodes[0];
  const meta=Z.ops[node.id]||{t:node.title||node.id,d:""};
  const d=el("div","card detail");
  const head=el("div","det-h");
  head.appendChild(el("div","det-b",(state.drill?(Z.ops[state.drill]||{}).t+" › ":"")+"L"+L.idx+" · "+String(node.cat).toUpperCase()));
  head.appendChild(el("h3",null,node.type==="tensor"?node.title:meta.t));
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
    body.appendChild(el("div","bh","INPUT BINDINGS · "+(ins.length+ts.length)+" 路输入"));
    ins.forEach(e=>{ const s=topo.nodes.find(n=>n.id===e.a); if(!s) return;
      const nm=s.type==="tensor"?s.title:((Z.ops[s.id]||{t:s.id}).t);
      body.appendChild(bindCard(e.kind==="residual"?"残差旁路":(e.kind==="weight"?"权重支路":"上游张量"),nm,s.io||s.shape||"-",s.io||s.shape||"-",e.kind==="residual"?"本层输入的残差流":"图中紧邻的上游节点"));
    });
    ts.forEach(t=>{
      body.appendChild(bindCard("权重输入",t.name,t.dtype+" · ["+symShape(t).join(", ")+"]",t.dtype+" · "+shp(t.shape),
        t.src==="header"?("checkpoint · "+t.file):"按已验证模板推导",fmt(prod(t.shape))+" parameters"));
    });
    if(!ins.length&&!ts.length) body.appendChild(el("div","src","— 无输入绑定 —"));
    const outs=topo.edges.filter(e=>e.a===node.id);
    body.appendChild(el("div","bh","OUTPUT BINDING · "+Math.max(1,outs.length)+" 路产物"));
    if(outs.length){ outs.forEach(e=>{ const s=topo.nodes.find(n=>n.id===e.b); if(!s) return;
      const nm=s.type==="tensor"?s.title:((Z.ops[s.id]||{t:s.id}).t);
      body.appendChild(bindCard("计算产物",nm,node.io||"-",node.io||"-","流向下游节点")); }); }
    else body.appendChild(bindCard("计算产物",meta.t,node.io||"-",node.io||"-","本层输出"));
  } else if(state.tab==="math"){
    body.appendChild(el("div","bh","数学定义"));
    body.appendChild(el("div","math",esc(node.f||"—")));
    body.appendChild(el("div","op-d",meta.d||""));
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
    snips.forEach(s=>{
      const box=el("div","codebox"); const hd=el("div","code-h");
      hd.appendChild(el("span","cbadge "+(s.src==="reference"?"ref":"va"),s.src==="reference"?Z.ui.codeRef:Z.ui.codeVa));
      hd.appendChild(el("span","code-p",esc(s.path)+":"+s.a+"-"+s.b));
      box.appendChild(hd); box.appendChild(el("pre","code",esc(s.code))); body.appendChild(box);
    });
  }
  d.appendChild(body);
  return d;
}
function renderAtlas(){
  const L=A.layers[state.layer], g=groupOf(state.layer);
  const v=$("#view"); v.innerHTML="";
  const grid=el("div","grid");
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
  grid.appendChild(renderDetail(L));
  v.appendChild(grid);
}


function sec(title, node){ const s=el("div","sec"); s.appendChild(el("h3",null,title)); s.appendChild(node); return s; }
function tbl(head, rows){
  const t=el("table"); const thead=el("tr"); head.forEach(h=>thead.appendChild(el("th",null,h))); t.appendChild(thead);
  rows.forEach(r=>{ const tr=el("tr"); r.forEach(c=>tr.appendChild(el("td","mono",c))); t.appendChild(tr); });
  const w=el("div","card pad"); w.appendChild(t); return w;
}
function viewOverview(){
  const v=el("div","");
  const st=el("div","stats");
  [["601 B","总参数"],["26.6 B","每 token 激活"],["1 M","上下文窗口"],["92 + 3","主干层 + MTP"],["352 / 8","专家总数 / 激活"],["23 / 72","稀疏层 / 滑窗层"]].forEach(([a,b])=>{
    const c=el("div","stat"); c.appendChild(el("div","v",a)); c.appendChild(el("div","l",b)); st.appendChild(c);
  });
  v.appendChild(st);
  v.appendChild(el("div","note",""));
  const intro=el("div","card pad");
  intro.innerHTML = "<p style='margin:0 0 8px'>Step-5-Preview 是阶跃星辰的稀疏 MoE 多模态模型。主干 92 层里，第 3~90 层是 MoE，第 0~2 与 91 层是稠密 FFN；注意力按 <code>sssF</code> 周期排布，72 层固定滑窗、23 层 DSA 稀疏检索。另有 3 层 MTP 用于投机解码。</p>"
    + "<p style='margin:0;color:var(--dim)'>本站的每一个形状、键名、dtype 都来自实测：官方 checkpoint 的 <code>config.json</code>、<code>model.safetensors.index.json</code>，以及各分片 safetensors 头部。标注<span class='pill gr'>实测</span>的层，其全部张量形状均直接读自权重文件；其余层按已验证模板推导。</p>";
  v.appendChild(sec("模型形态", intro));
  v.appendChild(sec("关键配置", tbl(["项","值"],[
    ["hidden_size",C.hidden],["attention","GQA "+C.heads+" Q / "+C.kvGroups+" KV, head_dim "+C.headDim],
    ["dense intermediate",C.inter],["experts",C.experts+" (top-"+C.topk+"), inner "+C.expertInner],
    ["shared expert inner",C.sharedInner],["router scaling",C.routerScale],["swiglu clamp",C.swigluLimit],
    ["sliding window",C.window],["vocab",fmt(C.vocab)],["max positions",fmt(C.ctx)],
    ["index tensors",fmt(A.meta.tensorCount)],["header-verified tensors",fmt(A.meta.headerTensors)]
  ])));
  const src=el("div","card pad"); A.meta.sources.forEach(s=>src.appendChild(el("div","kv")).appendChild(el("div","nm",esc(s))));
  v.appendChild(sec("数据来源",src));
  return v;
}
function viewAttention(){
  const v=el("div",""); const f=el("div","flow");
  const a=el("div","fbox"); a.innerHTML="<h4>滑动窗口层 · 72 层</h4><p>每个 query 只回看 512 个 token。KV 用环形缓冲，占用与上下文长度无关，约 108 MiB/请求。位置编码转全部 192 维，theta=1e4。</p>";
  const b=el("div","fbox"); b.innerHTML="<h4>DSA 稀疏层 · 23 层</h4><p>先用索引器给历史区域打分，选 top-512 个区域（每区 8 token），最多访问约 4104 个 token。只转前 64 维 RoPE，theta=1e7。KV 仍需全长保存。</p>";
  f.appendChild(a); f.appendChild(b); v.appendChild(sec("两条注意力路径",f));
  const s=A.sparse;
  v.appendChild(sec("DSA 参数", tbl(["项","值"],[
    ["proxy_dim",s.proxy_dim],["indexer heads",s.sparse_indexer_num_heads],["indexer kv heads",s.sparse_indexer_num_k_heads],
    ["provider groups",s.num_provider_groups],["indexer rope dim",s.sparse_indexer_rope_dim],
    ["topk regions",s.topk],["region block size",s.region_block_size],
    ["max tokens per query",s.topk*s.region_block_size+s.region_block_size],
    ["compression",s.compression_method],["attention impl",s.attention_impl],
    ["q / k norm",s.sparse_indexer_q_norm_type+" / "+s.sparse_indexer_k_norm_type]
  ])));
  const steps=el("div","card pad");
  [["1 投影","从 hidden 投影 qi(16x256)、ki(256)、zi(256)、w(16)"],
   ["2 压缩","每 8 token：对 z 逐维 softmax 得权重，加权求和 k，得到 1 个摘要向量"],
   ["3 打分","score = sum_h relu(q_h · summary) * w_h，加权 ReLU 而非点积 softmax"],
   ["4 选择","取 top-512 区域并补当前区域，翻译成物理 KV 位置"],
   ["5 注意力","只对选中区域做精确 GQA softmax"]].forEach(([t,d])=>{
    const r=el("div","kv"); r.appendChild(el("div","nm",t+" — "+d)); steps.appendChild(r);
  });
  v.appendChild(sec("DSA 计算流水",steps));
  v.appendChild(el("div","note","注：ssmax_s 在权重里存在，但参考实现明确不使用它——打分用的是加权 ReLU，没有 softmax 可供缩放。"));
  return v;
}
function viewMoE(){
  const v=el("div","");
  v.appendChild(sec("路由数学", tbl(["步骤","表达式"],[
    ["打分","p = sigmoid(x · W_gate^T)"],["选择","idx = topk(p + router_bias, 8)"],
    ["去偏","w = p[idx]"],["归一化","w = w / sum(w)"],["缩放","w = w * 3.0"],["专家","y = sum_j w_j · down_j(clamp_swiglu(gate_j(x), up_j(x)))"]
  ])));
  const box=el("div","card pad");
  box.appendChild(el("div","","352 个专家，每 token 命中 8 个。点击按钮模拟一次路由。"));
  const grid=el("div","experts"); const cells=[];
  for(let i=0;i<C.experts;i++){ const c=el("div","ex"); c.title="expert "+i; cells.push(c); grid.appendChild(c); }
  box.appendChild(grid);
  const info=el("div","note","未路由"); box.appendChild(info);
  const btn=el("button","btn","模拟一次路由"); btn.style.marginTop="10px";
  btn.onclick=()=>{ cells.forEach(c=>c.className="ex"); const pick=new Set();
    while(pick.size<C.topk) pick.add(Math.floor(Math.random()*C.experts));
    [...pick].forEach(i=>cells[i].className="ex hit");
    info.textContent="命中专家: "+[...pick].sort((a,b)=>a-b).join(", ")+" · 每专家 3 x "+C.expertInner+" x "+C.hidden+" 参数"; };
  box.appendChild(btn);
  v.appendChild(sec("专家阵列",box));
  v.appendChild(sec("规模", tbl(["项","值"],[
    ["每层专家参数",(C.experts*3*C.expertInner*C.hidden/1e9).toFixed(3)+" B"],
    ["每 token 激活专家参数",(C.topk*3*C.expertInner*C.hidden/1e6).toFixed(1)+" M"],
    ["共享专家",(3*C.sharedInner*C.hidden/1e6).toFixed(1)+" M / 层"],
    ["MoE 层数",A.quant.fp8Layers.length + A.quant.bf16ExpertLayers.length],
    ["TP8 每卡专家数",C.experts/8],["TP16 每卡专家数",C.experts/16]
  ])));
  return v;
}

function viewVision(){
  const v=el("div",""); const vc=A.vision, it=A.imageTokens;
  v.appendChild(sec("视觉塔配置", tbl(["项","值"],[
    ["model_type",vc.model_type],["layers",vc.layers],["width",vc.width],["heads",vc.heads],
    ["patch_size",vc.patch_size],["image_size",vc.image_size],["hidden_act",vc.hidden_act],
    ["layer scale init",vc.ls_init_value],["cls token",String(vc.use_cls_token)],["ln_post",String(vc.use_ln_post)],
    ["grid",(vc.image_size/vc.patch_size)+" x "+(vc.image_size/vc.patch_size)],
    ["overview tokens",it.overview],["crop tokens (504px)",it.crop]
  ])));
  const f=el("div","flow");
  [["conv1","3 -> 1536, kernel 14, stride 14"],["47 x block","LN + MHSA + LN + MLP(8960), LayerScale, 2D RoPE + abs posemb"],
   ["downsampler1","Conv2d 1536 -> 3072, k3 s2"],["downsampler2","Conv2d 3072 -> 6144, k3 s2"],
   ["projector","Linear 6144 -> 4096"]].forEach(([t,d])=>{
    const b=el("div","fbox"); b.innerHTML="<h4>"+t+"</h4><p>"+d+"</p>"; f.appendChild(b); });
  v.appendChild(sec("编码流水",f));
  const box=el("div","card pad");
  const show=A.visionTensors.filter(t=>!/resblocks\.(?!0\.)\d+\./.test(t.name));
  show.forEach(t=>{ const r=el("div","kv"); const l=el("div",""); l.appendChild(el("div","nm",esc(t.name))); r.appendChild(l);
    const rr=el("div",""); rr.style.textAlign="right"; rr.appendChild(el("div","sp",shp(t.shape))); rr.appendChild(el("span","dt "+t.dtype,t.dtype)); r.appendChild(rr); box.appendChild(r); });
  box.appendChild(el("div","note","共 "+A.visionTensors.length+" 个张量，此处只显示第 0 个 block 与塔级权重；全部为 BF16。"));
  v.appendChild(sec("权重（节选）",box));
  return v;
}
function viewQuant(){
  const v=el("div","");
  const box=el("div","card pad");
  const heat=el("div","heat");
  A.layers.forEach(L=>{
    let cls="dense", tip="dense FFN";
    if(L.kind==="mtp"){cls="mtp";tip="MTP";}
    else if(L.moe){ cls = L.expertDtype==="FP8"?"fp8":"bf16"; tip="experts "+L.expertDtype; }
    const c=el("div","hc "+cls,String(L.idx)); c.title="layer "+L.idx+" · "+tip;
    c.onclick=()=>{ state.layer=L.idx; state.op=null; setView("atlas"); };
    heat.appendChild(c);
  });
  box.appendChild(heat);
  const lg=el("div","legend");
  [["fp8","专家 FP8 (e4m3, 128x128 block)"],["bf16","专家 BF16"],["dense","稠密 FFN 层"],["mtp","MTP 层"]].forEach(([c,t])=>{
    const s=el("span",null,"<i class='hc "+c+"' style='display:inline-block'></i>"+t); lg.appendChild(s); });
  box.appendChild(lg);
  box.appendChild(el("div","note","点击方块跳转到该层的算子图谱。"));
  v.appendChild(sec("逐层精度地图",box));
  v.appendChild(sec("量化范围", tbl(["模块","精度"],[
    ["routed experts 第 "+A.quant.fp8Layers[0]+"~"+A.quant.fp8Layers[A.quant.fp8Layers.length-1]+" 层","FP8 E4M3 + 128x128 block scale"],
    ["routed experts 第 "+A.quant.bf16ExpertLayers.join(", ")+" 层","BF16（未量化）"],
    ["注意力 / 共享专家 / 稠密 FFN / embed / lm_head","BF16"],
    ["norm 权重 / router / scale","FP32"],["残差流","FP32"],["视觉塔","BF16"]
  ])));
  v.appendChild(sec("昇腾适配版对照", tbl(["项","官方 FP8","昇腾 W8A8-MXFP8"],[
    ["scale 字段","weight_scale_inv","weight_scale"],["block 粒度","128 x 128","32 元素 (MX)"],
    ["量化层","3~87","3~87（相同）"],["标注 FLOAT 的张量","—",A.quant.ascendFloat],
    ["标注 W8A8_MXFP8","—",A.quant.ascendMxfp8]
  ])));
  return v;
}
function viewCompare(){
  const s=A.compare.step5, g=A.compare.glm5;
  const rows=[["注意力底座",s.attn,g.attn],["层数",s.layers,g.layers],["hidden",s.hidden,g.hidden],
    ["索引器",s.indexer,g.indexer],["选择粒度",s.topk,g.topk],["稀疏层数",s.sparseLayers,g.sparseLayers],
    ["滑窗层数",s.slidingLayers,g.slidingLayers],["专家数",s.experts,g.experts],["专家隐层",s.expertInner,g.expertInner],
    ["MTP 层",s.mtp,g.mtp],["上下文",fmt(s.ctx),fmt(g.ctx)],["词表",fmt(s.vocab),fmt(g.vocab)]];
  const v=el("div","");
  v.appendChild(sec("Step-5-Preview vs GLM-5", tbl(["维度","Step-5-Preview","GLM-5"],rows)));
  const n=el("div","card pad");
  n.innerHTML="<p style='margin:0 0 8px'>两者都叫 DSA，但底座不同：GLM-5 是 MLA（KV 压成 512 维 latent），Step-5 是 GQA（4 组 x 192 显式 KV）。</p>"
   +"<p style='margin:0 0 8px'>索引器输入源也不同：GLM-5 的 wq_b 从 q 的低秩 latent(2048) 投影，Step-5 从 hidden(4096) 直接投影，并且多一个 z 投影用于区域压缩。</p>"
   +"<p style='margin:0;color:var(--dim)'>覆盖面相反：GLM-5 全部 78 层稀疏；Step-5 只有 23 层稀疏，其余 72 层退化为固定窗口。因此两者的 DSA 算子不能互相复用。</p>";
  v.appendChild(sec("本质差异",n));
  return v;
}
function viewDeploy(){
  const v=el("div","");
  v.appendChild(sec("已验证配置（vllm-ascend 官方文档）", tbl(["项","值"],[
    ["支持版本","vLLM Ascend v0.34.0rc1+"],["硬件","950DT，96GB x 8 / 节点（A3 不支持）"],
    ["权重","Eco-Tech/Step-5-Preview-w8a8-mxfp8"],["共置部署","2 节点 DP4 / TP4 / EP16，1M 上下文"],
    ["PD 分离","6 节点：P DP1/TP4/PP4+EP16，D DP8/TP4+EP32"],["PP 层切分","24,25,25,18（合计 92）"],
    ["投机解码",'--speculative-config {"num_speculative_tokens":3,"method":"mtp"}'],
    ["KV dtype","默认 BF16（未开 fp8 KV）"],["图模式","FULL_DECODE_ONLY"],
    ["解析器","--tool-call-parser step5 --reasoning-parser step5"]
  ])));
  v.appendChild(sec("精度基线", tbl(["数据集","分数"],[["GPQA Diamond","93.43"],["MMMU-Pro","76.13"],["DeepSWE","67.26"]])));
  const n=el("div","card pad");
  n.innerHTML="<p style='margin:0 0 8px'>KV 容量估算：每 token 每层 K+V = 2 x 4 x 192 = 1536 个元素。BF16 下 23 个稀疏层在 1M 上下文约需 66~69 GiB/请求；72 个滑窗层被 512 窗口限制在约 108 MiB。</p>"
   +"<p style='margin:0;color:var(--dim)'>因此长上下文的瓶颈是 KV 容量与带宽，而不是算力——这也是 fp8 KV 优化的价值所在。</p>";
  v.appendChild(sec("显存口径",n));
  return v;
}













const VIEWS = { overview:viewOverview, atlas:renderAtlas, attention:viewAttention, moe:viewMoE, vision:viewVision, quant:viewQuant, compare:viewCompare, deploy:viewDeploy };
function setView(name){
  state.view = name;
  [...document.querySelectorAll(".tab")].forEach(t=> t.classList.toggle("on", t.dataset.k===name));
  if(name==="atlas"){ renderAtlas(); return; }
  const v=$("#view"); v.innerHTML=""; v.appendChild(VIEWS[name]());
  window.scrollTo({top:0,behavior:"instant"});
}
function boot(){
  $("#tagline").textContent = Z.tagline;
  const b=$("#badges");
  [["601B","total"],["26.6B","active"],["1M","ctx"],["92+3","layers"],["352/8","experts"]].forEach(([v,l])=>{
    b.appendChild(el("span","badge","<b>"+v+"</b> "+l));
  });
  const tabs=$("#tabs");
  Object.keys(Z.nav).forEach(k=>{
    const t=el("div","tab",Z.nav[k]); t.dataset.k=k; t.onclick=()=>setView(k); tabs.appendChild(t);
  });
  setView("atlas");
  document.addEventListener("keydown", e=>{
    if(state.view!=="atlas") return;
    if(e.target.tagName==="INPUT") return;
    if(e.key==="ArrowDown"||e.key==="j"){ state.layer=Math.min(A.layers.length-1,state.layer+1); state.op=null; renderAtlas(); }
    if(e.key==="ArrowUp"||e.key==="k"){ state.layer=Math.max(0,state.layer-1); state.op=null; renderAtlas(); }
  });
}
window.__atlas = { state, setView, A, opsFor, tensorsFor, buildTopo, groupOf };
window.__edgePath = edgePath;
window.__nodeBox = nodeBox;
boot();
})();


