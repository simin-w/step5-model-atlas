(function(){
const A = window.ATLAS, Z = window.ZH, C = A.cfg;
const $ = (s,r)=> (r||document).querySelector(s);
const el = (tag,cls,html)=>{const n=document.createElement(tag); if(cls)n.className=cls; if(html!=null)n.innerHTML=html; return n;};
const esc = s => String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const fmt = n => n.toLocaleString("en-US");
const shp = a => "[" + a.join(", ") + "]";
const state = { view:"atlas", layer:3, op:null, tp:4, q:"", stack:[], tab:"io", detail:true };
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
  sliding_attn:"attention/flash_attention_v3.py",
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
const EXT={
  sparse_attn:[["cu_seqlens_q","[Nreq+1] int32","packed query 边界"],["seq_lens / context_lens","[Nreq] int32","各请求本步新增长度 / 已有历史长度"],["block_table","[Nreq, C] int32","逻辑页到物理页映射"],["kv_cache","PA_BBND [blocks, page, Nkv, D]","分页 KV，只 gather 选中 region"]],
  sliding_attn:[["cu_seqlens_q","[Nreq+1] int32","packed query 边界"],["seq_lens","[Nreq] int32","本步新增 token 数"],["block_table","[Nreq, C] int32","环形缓冲页表"]],
  topk:[["mean_cache","[Pg, Ps, 1, P] fp8","分页区域摘要缓存"],["actual_kv_lengths","[Nreq] int32","含当前 query 的 KV 长度，mask_mode=3"],["block_table","[Nreq, C] int32","摘要页表"],["cu_seq_lens","[Nreq+1] int32","packed 边界"]],
  score:[["mean_cache","[Pg, Ps, 1, P] fp8","区域摘要"],["actual_kv_lengths","[Nreq] int32","逐行候选上界"]],
  summary:[["pending_key / pending_z","[Nreq, 8, 1, P] bf16","未满区域的暂存"]],
  router:[["seq_lens","[Nreq] int32","用于 EP 的 token 分发"]]
};
function leafDefs(L,tp){
  const p=local(tp), S=A.sparse, D={};
  const Hi=Math.max(1,16/tp)/Math.max(1,C.kvGroups/tp);
  const put=(id,cat,f,sym,act)=>{ D[id]={id,cat,f,sym,act,io:sym,keys:K[id]||[],ref:REF[id]||"",va:VA[id]||"",ext:EXT[id]||[]}; };
  put("t_in","tensor","","[T, H] fp32 residual","[T, "+C.hidden+"] fp32");
  put("t_mid","tensor","","[T, H] fp32 residual","[T, "+C.hidden+"] fp32");
  put("t_out","tensor","","[T, H] fp32 residual","[T, "+C.hidden+"] fp32");
  put("t_x","tensor","","[T, H]","[T, "+C.hidden+"]");
  put("t_y","tensor","","[T, H]","[T, "+C.hidden+"]");
  put("t_o","tensor","","[T, N, D]","[T, "+p.qh+", "+C.headDim+"]");
  put("t_idx","tensor","","[G, T, topk+1] int32","["+p.kvh+", T, "+(S.topk+1)+"] int32");
  put("out_q","tensor","","[T, N, D]","[T, "+p.qh+", "+C.headDim+"]");
  put("out_k","tensor","","[T, Nkv, D]","[T, "+p.kvh+", "+C.headDim+"]");
  put("out_v","tensor","","[T, Nkv, D]","[T, "+p.kvh+", "+C.headDim+"]");
  put("add1","add","r = r + attn_out","[T, H] fp32","[T, "+C.hidden+"] fp32");
  put("add2","add","r = r + ffn_out","[T, H] fp32","[T, "+C.hidden+"] fp32");
  put("attn_sub","attn","norm -> qkv+rope -> attention -> gate+o_proj","[T, H] -> [T, H]","[T, "+C.hidden+"] -> [T, "+C.hidden+"]");
  put("ffn_sub","moe","post_norm -> MoE / dense FFN","[T, H] -> [T, H]","[T, "+C.hidden+"] -> [T, "+C.hidden+"]");
  if(L.kind==="mtp") put("mtp_fuse","mtp","h = eh_proj(cat(enorm(e), hnorm(h)))","[T, H] x2 -> [T, H]","[T, "+C.hidden+"] x2 -> [T, "+C.hidden+"]");
  put("input_norm","norm","y = x * rsqrt(mean(x^2)+eps) * w","[T, H] fp32 -> bf16","[T, "+C.hidden+"] fp32 -> bf16");
  put("q_proj","proj","q = x Wq^T","[T, H] -> [T, N*D]","[T, "+C.hidden+"] -> [T, "+p.q+"]");
  put("k_proj","proj","k = x Wk^T","[T, H] -> [T, Nkv*D]","[T, "+C.hidden+"] -> [T, "+p.kv+"]");
  put("v_proj","proj","v = x Wv^T","[T, H] -> [T, Nkv*D]","[T, "+C.hidden+"] -> [T, "+p.kv+"]");
  put("q_norm","attn","q = rmsnorm(q) * wq","axis = D","axis = "+C.headDim);
  put("k_norm","attn","k = rmsnorm(k) * wk","axis = D","axis = "+C.headDim);
  put("rope_apply","attn","rope(q,k)","span "+L.rotarySpan+"/D, theta "+L.ropeTheta,"span "+L.rotarySpan+"/"+C.headDim+", theta "+L.ropeTheta);
  put("qkv_rope","proj","fused GEMM -> split -> qk-norm -> rope","[T,H] -> q[T,N,D] kv[T,Nkv,D]","[T,"+C.hidden+"] -> q[T,"+p.qh+","+C.headDim+"] kv[T,"+p.kvh+","+C.headDim+"]");
  if(L.sparse){
    put("idx_q","dsa","qi = x Wqi^T","[T, H] -> [T, G, Hi, P]","[T, "+p.kvh+", "+Hi+", "+S.proxy_dim+"]");
    put("idx_k","dsa","ki = x Wki^T","[T, H] -> [T, 1, P]","[T, 1, "+S.proxy_dim+"] MQA");
    put("idx_z","dsa","zi = x Wzi^T","[T, H] -> [T, 1, P]","[T, 1, "+S.proxy_dim+"]");
    put("idx_w","dsa","w = x Ww^T","[T, H] -> [T, G, Hi] fp32","[T, "+p.kvh+", "+Hi+"] fp32");
    put("idx_qnorm","dsa","qi = rmsnorm(qi); rope","axis = P","axis = "+S.proxy_dim);
    put("idx_knorm","dsa","ki = layernorm(ki); rope","axis = P (+bias)","axis = "+S.proxy_dim);
    put("summary","dsa","a=softmax_tokens(z); s_r=sum_t a_t*k_t","mean_cache [Pg, Ps, 1, P] fp8","分页摘要，R=ceil(ctx/"+S.region_block_size+")");
    put("score","dsa","score=sum_h relu(qi_h . s_r)*w_h","scores [G, T, R] fp32","["+p.kvh+", T, R] fp32，R 逐行裁剪");
    put("topk","dsa","fused score+topk+sort (mask_mode=3)","ids [G, T, topk] -> packed [G, T, topk+1]","["+p.kvh+", T, "+S.topk+"] -> ["+p.kvh+", T, "+(S.topk+1)+"]");
    put("dsa_indexer","dsa","project -> norm -> compress -> score -> topk","counts [G, T]","每行 min(topk, floor(pos/"+S.region_block_size+"))+1");
    put("sparse_attn","dsa","GBSA: gather selected regions, exact softmax","q[T,N,D] + PA_BBND -> [T,N,D]","q[T,"+p.qh+","+C.headDim+"] -> [T,"+p.qh+","+C.headDim+"]");
  } else {
    put("sliding_attn","attn","causal band attention, window W","q[T,N,D], W="+C.window,"q[T,"+p.qh+","+C.headDim+"], window "+C.window);
  }
  put("gate_proj","proj","g = x Wg^T","[T, H] -> [T, N]","[T, "+C.hidden+"] -> [T, "+p.g+"]");
  put("gate_apply","proj","o = o * bf16(sigmoid(g))","[T,N,D] * [T,N,1]","逐 head 广播 "+C.headDim+" 维");
  put("o_proj","proj","y = o Wo^T (RowParallel, local)","[T, N*D] -> [T, H]","[T, "+p.q+"] -> [T, "+C.hidden+"] 局部未归约");
  put("gate_o","proj","gated_scale + o_proj","[T, N*D] -> [T, H]","[T, "+p.q+"] -> [T, "+C.hidden+"]");
  put("post_norm","norm","y = rmsnorm(r) * w","[T, H] fp32 -> bf16","[T, "+C.hidden+"] fp32 -> bf16");
  if(L.moe){
    put("router","moe","p=sigmoid(xWg^T); i=topk(p+bias,K); w=norm(p[i])*scale","[T, H] -> idx[T,K] w[T,K]","[T, "+C.hidden+"] -> [T, "+C.topk+"]");
    put("experts","moe","grouped GEMM over local experts","[T, H] -> [T, H]",p.experts+" experts/rank, inner "+C.expertInner);
    put("shared","moe","y=down(clamp_swiglu(gate(x),up(x)))","[T, H] -> [T, H]","inner "+C.sharedInner+"，全部 token");
    put("moe_block","moe","route top-K of E + shared expert","[T, H] -> [T, H]","[T, "+C.hidden+"] -> [T, "+C.hidden+"]");
  } else {
    put("dense_mlp","moe","y=down(clamp_swiglu(gate(x),up(x)))","[T,H] -> [T,I] -> [T,H]","[T,"+C.hidden+"] -> [T,"+(L.kind==="mtp"?C.inter:p.inter)+"] -> [T,"+C.hidden+"]");
  }
  if(L.kind==="mtp") put("mtp_head","mtp","logits = rmsnorm(h) Wout^T","[T, H] -> [T, V]","[T, "+C.hidden+"] -> [T, "+C.vocab+"]");
  if(D.sliding_attn) D.sliding_attn.math = "记请求 r 的第 i 个 query，绝对位置 p = context_len[r] + i。\n\n[1] GQA 映射：Q head h 用哪一组 KV\n    g(h) = floor(h / (N / Nkv))      TP1: 64/4=16 个 Q head 共享 1 组\n\n[2] 可见 key 集合（因果 ∩ 滑窗）\n    J(p) = { q | max(0, p-511) <= q <= p }\n    p < 512 时自动截断为 {0..p}，无需 padding\n\n[3] 打分（缩放 1/sqrt(D)）\n    s[h,q] = dot(Q[p,h,:], Kcache[g(h),q,:]) / sqrt(192)\n\n[4] softmax（FP32 累加）\n    a[h,q] = exp(s[h,q]) / sum_{q' in J(p)} exp(s[h,q'])\n\n[5] 加权求和\n    O[p,h,:] = sum_{q in J(p)} a[h,q] * Vcache[g(h),q,:]\n\n输出 [T,N,D] -> reshape [T, N*D]，再交给逐头门控。\n注意：本步新算的 K/V 先写入环形缓冲，再参与上式；\n      缓冲只有 512 槽，更早的 K/V 已被覆盖丢弃。";
  if(D.sparse_attn) D.sparse_attn.math = "记请求 r 的第 i 个 query，绝对位置 p = context_len[r] + i。\n\n[1] 索引器选区（每个 KV group 独立）\n    score[g,p,r] = sum_h relu(dot(qi[g,p,h], summary[r])) * w[g,p,h]\n    候选 r < floor(p/8)          当前区域不参与竞争\n    S(g,p) = top512(score) + { floor(p/8) }   共 <= 513 个区域\n\n[2] 展开成 token 集合\n    J(g,p) = ( 并集_{r in S(g,p)} tokens(r) ) ∩ { q <= p }\n    满区域 8 个 token；当前区域只有 p%8+1 个\n    |J| <= 512*8 + 8 = 4104\n\n[3] GQA 映射：同组 16 个 Q head 共享同一个 J\n    g(h) = floor(h / (N / Nkv))\n\n[4] 精确打分（只在选中 token 上，不是近似）\n    s[h,q] = dot(Q[p,h,:], Kcache[g(h),q,:]) / sqrt(192)\n\n[5] softmax（FP32）+ 加权求和\n    a[h,q] = softmax over J(g(h),p)\n    O[p,h,:] = sum_{q in J} a[h,q] * Vcache[g(h),q,:]\n\n输出 [T,N,D] -> [T, N*D]。\n稀疏的是「访问哪些 token」，块内数学与全注意力完全一致。\nK/V 全长保存（不截断），因为选区可能落在任意远处。";
  const TT={t_in:"X · hidden_states / residual stream",t_mid:"U · updated residual stream",t_out:"Y · layer output residual",
    t_x:"x · 上游输入",t_y:"y · 本子层输出",t_o:"o · attention output",t_idx:"selected region ids",
    out_q:"q · rotated",out_k:"k · rotated",out_v:"v · raw"};
  Object.keys(TT).forEach(k=>{ if(D[k]) D[k].title=TT[k]; });
  ["attn_sub","ffn_sub"].concat(Object.keys(COMPOSITE)).forEach(cid=>{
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
const ROW_H=104;
const HGT={tensor:78,weight:74,op:70,comp:74,add:40,state:70};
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








