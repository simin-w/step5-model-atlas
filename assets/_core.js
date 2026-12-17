(function(){
const A = window.ATLAS, Z = window.ZH, C = A.cfg;
const $ = (s,r)=> (r||document).querySelector(s);
const el = (tag,cls,html)=>{const n=document.createElement(tag); if(cls)n.className=cls; if(html!=null)n.innerHTML=html; return n;};
const esc = s => String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const fmt = n => n.toLocaleString("en-US");
const shp = a => "[" + a.join(", ") + "]";
const state = { view:"atlas", layer:3, op:null, tp:4, filter:"all", q:"", stack:[], tab:"io", detail:true };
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
const SUBS={
  attn_sub:{t:"注意力子层",d:"输入归一化 → QKV 投影与 RoPE → 注意力 → 逐头门控与输出投影。点开看内部四个阶段。"},
  ffn_sub:{t:"前馈子层",d:"后置归一化 → MoE 或稠密 FFN。点开看内部。"}
};
function childrenOf(id,L){
  if(id==="attn_sub") return ["input_norm","qkv_rope"].concat(L.sparse?["dsa_indexer",'sparse_attn']:["sliding_attn"]).concat(["gate_o"]);
  if(id==="ffn_sub") return ["post_norm", L.moe?"moe_block":"dense_mlp"];
  return COMPOSITE[id]||[];
}
function isComp(id,L){ return id==="attn_sub"||id==="ffn_sub"||!!COMPOSITE[id]; }
function leavesOf(id,L){
  if(!isComp(id,L)) return [id];
  return childrenOf(id,L).flatMap(c=>leavesOf(c,L));
}
function leafDefs(L,tp){
  const p=local(tp), S=A.sparse, D={};
  const B="[B, S, ";
  const put=(id,cat,f,sym,act)=>{ D[id]={id,cat,f,sym,act,io:sym,keys:K[id]||[],ref:REF[id]||"",va:VA[id]||""}; };
  put("t_in","tensor","","[B, S, H]",B+C.hidden+"] fp32");
  put("t_mid","tensor","","[B, S, H]",B+C.hidden+"] fp32");
  put("t_out","tensor","","[B, S, H]",B+C.hidden+"] fp32");
  put("t_x","tensor","","[B, S, H]",B+C.hidden+"]");
  put("t_y","tensor","","[B, S, H]",B+C.hidden+"]");
  put("t_o","tensor","","[B, S, Nq, D]",B+p.qh+", "+C.headDim+"]");
  put("t_idx","tensor","","[B, S, Nkv, topk]",B+C.kvGroups+", "+S.topk+"]");
  put("out_q","tensor","","[B, S, Nq, D]",B+p.qh+", "+C.headDim+"]");
  put("out_k","tensor","","[B, S, Nkv, D]",B+p.kvh+", "+C.headDim+"]");
  put("out_v","tensor","","[B, S, Nkv, D]",B+p.kvh+", "+C.headDim+"]");
  put("add1","add","r = r + attn_out","[B, S, H] fp32",B+C.hidden+"] fp32");
  put("add2","add","r = r + ffn_out","[B, S, H] fp32",B+C.hidden+"] fp32");
  put("attn_sub","attn","norm -> qkv+rope -> attention -> gate+o_proj","[B,S,H] -> [B,S,H]",B+C.hidden+"] -> "+B+C.hidden+"]");
  put("ffn_sub","moe","post_norm -> MoE / dense FFN","[B,S,H] -> [B,S,H]",B+C.hidden+"] -> "+B+C.hidden+"]");
  if(L.kind==="mtp") put("mtp_fuse","mtp","h = eh_proj(concat(enorm(e), hnorm(h)))","[B,S,H] x2 -> [B,S,H]",B+C.hidden+"] x2 -> "+B+C.hidden+"]");
  put("input_norm","norm","y = x * rsqrt(mean(x^2)+eps) * w","[B,S,H] -> [B,S,H]",B+C.hidden+"] fp32 -> bf16");
  put("q_proj","proj","q = x Wq^T","[B,S,H] -> [B,S,Nq,D]",B+C.hidden+"] -> "+B+p.qh+", "+C.headDim+"]");
  put("k_proj","proj","k = x Wk^T","[B,S,H] -> [B,S,Nkv,D]",B+C.hidden+"] -> "+B+p.kvh+", "+C.headDim+"]");
  put("v_proj","proj","v = x Wv^T","[B,S,H] -> [B,S,Nkv,D]",B+C.hidden+"] -> "+B+p.kvh+", "+C.headDim+"]");
  put("q_norm","attn","q = rmsnorm(q) * wq","axis = D","axis = "+C.headDim);
  put("k_norm","attn","k = rmsnorm(k) * wk","axis = D","axis = "+C.headDim);
  put("rope_apply","attn","rope(q,k)","span "+L.rotarySpan+"/D, theta "+L.ropeTheta,"span "+L.rotarySpan+"/"+C.headDim+", theta "+L.ropeTheta);
  put("qkv_rope","proj","q/k/v = xW^T; q,k = rmsnorm; rope","[B,S,H] -> q[B,S,Nq,D] kv[B,S,Nkv,D]",B+C.hidden+"] -> q"+B+p.qh+","+C.headDim+"] kv"+B+p.kvh+","+C.headDim+"]");
  if(L.sparse){
    put("idx_q","dsa","qi = x Wqi^T","[B,S,H] -> [B,S,Ni,P]",B+C.hidden+"] -> "+B+p.idx+", "+S.proxy_dim+"]");
    put("idx_k","dsa","ki = x Wki^T","[B,S,H] -> [B,S,P]",B+C.hidden+"] -> "+B+S.proxy_dim+"]");
    put("idx_z","dsa","zi = x Wzi^T","[B,S,H] -> [B,S,P]",B+C.hidden+"] -> "+B+S.proxy_dim+"]");
    put("idx_w","dsa","w = x Ww^T","[B,S,H] -> [B,S,Ni]",B+C.hidden+"] -> "+B+p.idx+"] fp32");
    put("idx_qnorm","dsa","qi = rmsnorm(qi); rope","axis = P","axis = "+S.proxy_dim);
    put("idx_knorm","dsa","ki = layernorm(ki); rope","axis = P (+bias)","axis = "+S.proxy_dim);
    put("summary","dsa","a=softmax_tokens(z); s_r=sum_t a_t*k_t","[B,R,P]",B+"R, "+S.proxy_dim+"], R=ceil(T/"+S.region_block_size+")");
    put("score","dsa","score=sum_h relu(qi_h . s_r)*w_h","[B*Nkv, S, R] fp32","[B*"+C.kvGroups+", S, R] fp32");
    put("topk","dsa","idx=topk(score,topk)+current","[B*Nkv, S, topk]","[B*"+C.kvGroups+", S, "+S.topk+"]");
    put("dsa_indexer","dsa","project -> norm -> compress -> score -> topk","<= topk*region keys/query","<= "+(S.topk*S.region_block_size+S.region_block_size)+" keys/query");
    put("sparse_attn","dsa","softmax(qk^T/sqrt(D))v on selected regions","[B,S,Nq,D]",B+p.qh+", "+C.headDim+"]");
  } else {
    put("sliding_attn","attn","softmax(qk^T/sqrt(D))v, window W","[B,S,Nq,D], W="+C.window,B+p.qh+", "+C.headDim+"], window "+C.window);
  }
  put("gate_proj","proj","g = x Wg^T","[B,S,H] -> [B,S,Nq]",B+C.hidden+"] -> "+B+p.g+"]");
  put("gate_apply","proj","o = o * bf16(sigmoid(g))","per head over D","per head over "+C.headDim);
  put("o_proj","proj","y = o Wo^T","[B,S,Nq*D] -> [B,S,H]",B+p.q+"] -> "+B+C.hidden+"] local");
  put("gate_o","proj","o=(o*sigmoid(xWg^T))Wo^T","[B,S,Nq*D] -> [B,S,H]",B+p.q+"] -> "+B+C.hidden+"]");
  put("post_norm","norm","y = rmsnorm(r) * w","[B,S,H] -> [B,S,H]",B+C.hidden+"] fp32 -> bf16");
  if(L.moe){
    put("router","moe","p=sigmoid(xWg^T); i=topk(p+bias,K); w=norm(p[i])*scale","[B,S,H] -> [B,S,K]",B+C.hidden+"] -> "+B+C.topk+"]");
    put("experts","moe","y=sum_j w_j*down_j(clamp_swiglu(gate_j,up_j))","E experts, inner Ei",p.experts+" experts/rank, inner "+C.expertInner);
    put("shared","moe","y=down(clamp_swiglu(gate(x),up(x)))","inner Es, all tokens","inner "+C.sharedInner);
    put("moe_block","moe","route top-K of E + shared expert","[B,S,H] -> [B,S,H]",B+C.hidden+"] -> "+B+C.hidden+"]");
  } else {
    put("dense_mlp","moe","y=down(clamp_swiglu(gate(x),up(x)))","[B,S,H] -> [B,S,I] -> [B,S,H]",B+C.hidden+"] -> "+B+(L.kind==="mtp"?C.inter:p.inter)+"] -> "+B+C.hidden+"]");
  }
  if(L.kind==="mtp") put("mtp_head","mtp","logits = rmsnorm(h) Wout^T","[B,S,H] -> [B,S,V]",B+C.hidden+"] -> "+B+C.vocab+"]");
  const TT={t_in:"X · hidden_states / residual stream",t_mid:"U · updated residual stream",t_out:"Y · layer output residual",
    t_x:"x · 上游输入",t_y:"y · 本子层输出",t_o:"o · attention output",t_idx:"selected region ids",
    out_q:"q · rotated",out_k:"k · rotated",out_v:"v · raw"};
  Object.keys(TT).forEach(k=>{ if(D[k]) D[k].title=TT[k]; });  ["attn_sub","ffn_sub"].concat(Object.keys(COMPOSITE)).forEach(cid=>{
    if(D[cid]) D[cid].keys = leavesOf(cid,L).flatMap(k=>K[k]||[]);
  });
  return D;
}
function levelIds(L,level){
  if(!level){ const a=["t_in","attn_sub","add1","t_mid","ffn_sub","add2","t_out"];
    if(L.kind==="mtp") return ["mtp_fuse"].concat(a).concat(["mtp_head"]); return a; }
  if(level==="attn_sub") return ["t_x","input_norm","qkv_rope"].concat(L.sparse?["dsa_indexer","sparse_attn"]:["sliding_attn"]).concat(["gate_o","t_y"]);
  if(level==="ffn_sub") return ["t_x","post_norm",L.moe?"moe_block":"dense_mlp","t_y"];
  if(level==="qkv_rope") return ["t_x","q_proj","k_proj","v_proj","q_norm","k_norm","rope_apply","out_q","out_k","out_v"];
  if(level==="dsa_indexer") return ["t_x","idx_q","idx_k","idx_z","idx_w","idx_qnorm","idx_knorm","summary","score","topk","t_idx"];
  if(level==="gate_o") return ["t_o","gate_proj","gate_apply","o_proj","t_y"];
  if(level==="moe_block") return ["t_x","router","experts","shared","t_y"];
  return [];
}
function opsFor(L,tp,level){ const D=leafDefs(L,tp); return levelIds(L,level).map(id=>D[id]).filter(Boolean); }
function tensorsFor(L,op){ return L.tensors.filter(t=>(op.keys||[]).some(re=>re.test(t.name))); }
const TOPCOL=[{x:0,w:40},{x:74,w:320},{x:426,w:210},{x:668,w:230}];
const SUBCOL=[{x:0,w:236},{x:266,w:236},{x:532,w:236}];
const ROW_H=92;
const HGT={tensor:60,weight:68,op:66,comp:70,add:40,state:60};
function shortKey(names){
  if(!names.length) return "";
  const s=names[0].replace(/^model\.layers\.\d+\./,"").replace(/\.weight$/,"");
  return names.length>1 ? s+" +"+(names.length-1) : s;
}
function buildTopo(L,tp,level){
  const D=leafDefs(L,tp), nodes=[], edges=[];
  const wide = !level || level==="attn_sub" || level==="ffn_sub";
  const cols = wide?TOPCOL:SUBCOL;
  const push=o=>{ nodes.push(o); return o; };
  const node=(id,col,row,forceType)=>{ const d=D[id]; if(!d) return null;
    const type = forceType || (d.cat==="tensor"?"tensor":(d.cat==="add"?"add":(isComp(id,L)?"comp":"op")));
    return push(Object.assign({},d,{type,col,row})); };
  const weight=(id,row,parent)=>{ const d=D[parent]; if(!d||!d.keys.length) return null;
    const names=L.tensors.filter(t=>d.keys.some(re=>re.test(t.name))).map(t=>t.name);
    if(!names.length) return null;
    return push({id,type:"weight",cat:"weight",col:2,row,title:shortKey(names),sym:names.length+" 个权重键",act:names.length+" tensors",keys:d.keys,parent,f:d.f,io:d.sym}); };
  const link=(a,b,kind)=>edges.push({a,b,kind:kind||"main"});
  let row=0;
  if(!level){
    if(L.kind==="mtp"){ node("mtp_fuse",1,row,"op"); weight("w_fuse",row,"mtp_fuse"); link("mtp_fuse","t_in"); link("w_fuse","mtp_fuse","weight"); row++; }
    node("t_in",1,row++);
    node("attn_sub",1,row); weight("w_attn",row,"attn_sub"); link("t_in","attn_sub"); link("w_attn","attn_sub","weight"); row++;
    node("add1",1,row++); link("attn_sub","add1"); link("t_in","add1","residual");
    node("t_mid",1,row++); link("add1","t_mid");
    node("ffn_sub",1,row); weight("w_ffn",row,"ffn_sub"); link("t_mid","ffn_sub"); link("w_ffn","ffn_sub","weight"); row++;
    node("add2",1,row++); link("ffn_sub","add2"); link("t_mid","add2","residual");
    node("t_out",1,row++); link("add2","t_out");
    if(L.kind==="mtp"){ node("mtp_head",1,row,"op"); weight("w_head",row,"mtp_head"); link("t_out","mtp_head"); link("w_head","mtp_head","weight"); row++; }
    return {nodes,edges,rows:row,cols};
  }
  if(level==="attn_sub"){
    node("t_x",1,row++);
    node("input_norm",1,row); weight("w_in",row,"input_norm"); link("t_x","input_norm"); link("w_in","input_norm","weight"); row++;
    node("qkv_rope",1,row); weight("w_qkv",row,"qkv_rope"); link("input_norm","qkv_rope"); link("w_qkv","qkv_rope","weight");
    const attn=L.sparse?"sparse_attn":"sliding_attn";
    if(L.sparse){ node("dsa_indexer",3,row); link("input_norm","dsa_indexer","branch"); link("dsa_indexer",attn,"branch"); }
    row++;
    node(attn,1,row++,"op"); link("qkv_rope",attn);
    node("gate_o",1,row); weight("w_gate",row,"gate_o"); link(attn,"gate_o"); link("w_gate","gate_o","weight"); row++;
    node("t_y",1,row++); link("gate_o","t_y");
    return {nodes,edges,rows:row,cols};
  }
  if(level==="ffn_sub"){
    node("t_x",1,row++);
    node("post_norm",1,row); weight("w_post",row,"post_norm"); link("t_x","post_norm"); link("w_post","post_norm","weight"); row++;
    const ff=L.moe?"moe_block":"dense_mlp";
    node(ff,1,row); weight("w_ff",row,ff); link("post_norm",ff); link("w_ff",ff,"weight"); row++;
    node("t_y",1,row++); link(ff,"t_y");
    return {nodes,edges,rows:row,cols};
  }
  if(level==="qkv_rope"){
    node("t_x",1,0);
    node("q_proj",0,1,"op"); node("k_proj",1,1,"op"); node("v_proj",2,1,"op");
    node("q_norm",0,2,"op"); node("k_norm",1,2,"op"); node("rope_apply",1,3,"op");
    node("out_q",0,4); node("out_k",1,4); node("out_v",2,4);
    link("t_x","q_proj"); link("t_x","k_proj"); link("t_x","v_proj");
    link("q_proj","q_norm"); link("k_proj","k_norm");
    link("q_norm","rope_apply"); link("k_norm","rope_apply");
    link("rope_apply","out_q"); link("rope_apply","out_k"); link("v_proj","out_v");
    return {nodes,edges,rows:5,cols};
  }
  if(level==="dsa_indexer"){
    node("t_x",1,0);
    node("idx_q",0,1,"op"); node("idx_k",1,1,"op"); node("idx_z",2,1,"op");
    node("idx_qnorm",0,2,"op"); node("idx_knorm",1,2,"op");
    node("idx_w",0,3,"op"); node("summary",1,3,"op");
    node("score",1,4,"op"); node("topk",1,5,"op"); node("t_idx",1,6);
    link("t_x","idx_q"); link("t_x","idx_k"); link("t_x","idx_z");
    link("idx_q","idx_qnorm"); link("idx_k","idx_knorm");
    link("idx_knorm","summary"); link("idx_z","summary"); link("t_x","idx_w","branch");
    link("idx_qnorm","score"); link("summary","score"); link("idx_w","score");
    link("score","topk"); link("topk","t_idx");
    return {nodes,edges,rows:7,cols};
  }
  if(level==="gate_o"){
    node("t_o",1,0); node("gate_proj",2,0,"op"); node("gate_apply",1,1,"op"); node("o_proj",1,2,"op"); node("t_y",1,3);
    link("t_o","gate_proj","branch"); link("t_o","gate_apply"); link("gate_proj","gate_apply","branch");
    link("gate_apply","o_proj"); link("o_proj","t_y");
    return {nodes,edges,rows:4,cols};
  }
  node("t_x",1,0); node("router",1,1,"op"); node("experts",1,2,"op"); node("shared",2,2,"op"); node("t_y",1,3);
  link("t_x","router"); link("router","experts"); link("t_x","shared","branch");
  link("experts","t_y"); link("shared","t_y","branch");
  return {nodes,edges,rows:4,cols};
}



