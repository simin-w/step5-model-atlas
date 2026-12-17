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



