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



function layerStats(){
  const main=A.layers.filter(l=>l.idx<C.layers), mtp=A.layers.filter(l=>l.idx>=C.layers);
  const s=main.filter(l=>l.attn==="sliding_attention").length;
  const f=main.filter(l=>l.attn==="full_attention").length;
  const ms=mtp.filter(l=>l.attn==="sliding_attention").length;
  const kvPerTok=2*C.kvGroups*C.headDim*2;
  return {slide:s, full:f, mtpSlide:ms, allSlide:s+ms,
    slideMiB:((s+ms)*C.window*kvPerTok/1048576),
    fullGiB:(f*kvPerTok*C.ctx/1073741824)};
}function sec(title, node){ const s=el("div","sec"); s.appendChild(el("h3",null,title)); s.appendChild(node); return s; }
function tbl(head, rows){
  const t=el("table"); const thead=el("tr"); head.forEach(h=>thead.appendChild(el("th",null,h))); t.appendChild(thead);
  rows.forEach(r=>{ const tr=el("tr"); r.forEach(c=>tr.appendChild(el("td","mono",c))); t.appendChild(tr); });
  const w=el("div","card pad"); w.appendChild(t); return w;
}
function viewOverview(){
  const v=el("div","");
  const st=el("div","stats");
  [["601 B","总参数"],["26.6 B","每 token 激活"],["1 M","上下文窗口"],["92 + 3","主干层 + MTP"],["352 / 8","专家总数 / 激活"],["23 / 69","稀疏层 / 滑窗层（主干）"]].forEach(([a,b])=>{
    const c=el("div","stat"); c.appendChild(el("div","v",a)); c.appendChild(el("div","l",b)); st.appendChild(c);
  });
  v.appendChild(st);
  v.appendChild(el("div","note",""));
  const intro=el("div","card pad");
  intro.innerHTML = "<p style='margin:0 0 8px'>Step-5-Preview 是阶跃星辰的稀疏 MoE 多模态模型。主干 92 层里，第 3~90 层是 MoE，第 0~2 与 91 层是稠密 FFN；注意力按 <code>sssF</code> 周期排布，69 层固定滑窗、23 层 DSA 稀疏检索。另有 3 层 MTP 用于投机解码，它们也是滑窗，因此全模型 95 层共 72 层滑窗。</p>"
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
  const a=el("div","fbox"); a.innerHTML="<h4>滑动窗口层 · 主干 69 层（+3 MTP）</h4><p>每个 query 只回看 512 个 token。KV 用环形缓冲，占用与上下文长度无关，72 层合计约 "+layerStats().slideMiB.toFixed(0)+" MiB/请求。位置编码转全部 192 维，theta=1e4。</p>";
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
    ["model_type",vc.model_type],["layers",vc.layers],["width",vc.width],["heads",vc.heads],["head_dim",vc.width/vc.heads],
    ["patch_size",vc.patch_size],["image_size",vc.image_size],["hidden_act",vc.hidden_act],
    ["layer scale init",vc.ls_init_value],["cls token",String(vc.use_cls_token)],["ln_post",String(vc.use_ln_post)],
    ["grid",(vc.image_size/vc.patch_size)+" x "+(vc.image_size/vc.patch_size)],
    ["overview tokens",it.overview],["crop tokens (504px)",it.crop]
  ])));
  const f=el("div","flow");
  [["conv1","3 -> 1536, kernel 14, stride 14"],["47 x block","LN -> MHSA (QKV 融合 in_proj [3W,W]) -> LN -> MLP(8960); LayerScale, 2D RoPE + abs posemb"],
   ["downsampler1","Conv2d 1536 -> 3072, k3 s2"],["downsampler2","Conv2d 3072 -> 6144, k3 s2"],
   ["projector","Linear 6144 -> 4096"]].forEach(([t,d])=>{
    const b=el("div","fbox"); b.innerHTML="<h4>"+t+"</h4><p>"+d+"</p>"; f.appendChild(b); });
  v.appendChild(sec("编码流水",f));
  const box=el("div","card pad");
  const show=A.visionTensors.filter(t=>!/resblocks\.(?!0\.)\d+\./.test(t.name));
  show.forEach(t=>{ const r=el("div","kv"); const l=el("div",""); l.appendChild(el("div","nm",esc(t.name))); r.appendChild(l);
    const rr=el("div",""); rr.style.textAlign="right"; rr.appendChild(el("div","sp",shp(t.shape))); rr.appendChild(el("span","dt "+t.dtype,t.dtype)); r.appendChild(rr); box.appendChild(r); });
  box.appendChild(el("div","note","共 "+A.visionTensors.length+" 个张量；此处显示第 0 个 block 的 14 个与塔级 9 个，合计 23；全部 BF16。"));
  v.appendChild(sec("权重（节选）",box));
  const nam=el("div","card pad");
  nam.innerHTML="<p style='margin:0 0 8px'>视觉塔用 PyTorch <code>nn.MultiheadAttention</code> 的<b>融合 QKV</b>：<code>in_proj_weight [4608, 1536]</code>，4608 = 3 x 1536，就是 Q/K/V 三份拼在一起。与文本塔的独立 <code>q_proj / k_proj / v_proj</code> 只是打包方式不同，都是 MHSA，不存在矛盾。</p>"
    +"<p style='margin:0;color:var(--dim)'>但上游确实有命名不一致：官方 <code>config.json</code> 的量化排除表写的是 <code>attn.q_proj / k_proj / v_proj / qkv_proj</code> 和 <code>mlp.fc1 / fc2</code>，实际权重里这些键<b>一个都不存在</b>，真名是 <code>attn.in_proj_weight</code> 与 <code>mlp.c_fc / c_proj</code>。加载器必须以权重键为准。</p>";
  v.appendChild(sec("命名对照（实测）",nam));
  return v;
}
function viewQuant(){
  const q=A.quant, src=state.quantSrc||"official";
  const v=el("div","");
  const sw=el("div","qsrc");
  [["official","官方 FP8 checkpoint"],["ascend","昇腾 W8A8-MXFP8"]].forEach(([k,t])=>{
    const b=el("div","qbtn"+(src===k?" on":""),t);
    b.onclick=()=>{ state.quantSrc=k; setView("quant"); }; sw.appendChild(b);
  });
  sw.appendChild(el("span","qhint",src==="official"?"依据：weight_scale_inv 是否存在":"依据：quant_model_description.json 逐张量标注"));
  v.appendChild(sw);
  const box=el("div","card pad");
  const heat=el("div","heat");
  A.layers.forEach(L=>{
    let cls="dense", tip="稠密 FFN 层（无路由专家）";
    if(L.kind==="mtp"){ cls="mtp"; tip="MTP 层"; }
    else if(L.moe){
      const isQ = src==="official" ? q.fp8Layers.includes(L.idx) : q.ascendFp8Layers.includes(L.idx);
      cls = isQ?"fp8":"bf16";
      tip = "路由专家 "+(isQ?(src==="official"?"FP8 e4m3":"W8A8 MXFP8"):"BF16 未量化");
    }
    const c=el("div","hc "+cls,String(L.idx)); c.title="layer "+L.idx+" · "+tip;
    c.onclick=()=>{ state.layer=L.idx; state.op=null; state.stack=[]; setView("atlas"); };
    heat.appendChild(c);
  });
  box.appendChild(heat);
  const lg=el("div","legend");
  [["fp8",src==="official"?"专家 FP8 e4m3":"专家 W8A8 MXFP8"],["bf16","专家 BF16（未量化）"],["dense","稠密 FFN 层"],["mtp","MTP 层"]].forEach(([c,t])=>{
    lg.appendChild(el("span",null,"<i class='hc "+c+"' style='display:inline-block'></i>"+t)); });
  box.appendChild(lg);
  box.appendChild(el("div","note","点击方块跳转到该层的算子图谱。颜色完全由权重文件推导，不是按层号写死。"));
  v.appendChild(sec("逐层精度地图",box));
  v.appendChild(sec("两个 checkpoint 对照", tbl(["项","官方 FP8","昇腾 W8A8-MXFP8"],[
    ["量化层范围",q.officialRange,q.ascendRange],
    ["量化层数",q.fp8Layers.length,q.ascendFp8Layers.length],
    ["未量化专家层",q.officialBf16.join(", "),q.ascendBf16.join(", ")],
    ["scale 字段","weight_scale_inv","weight_scale"],
    ["scale 张量数",q.officialScaleTensors,q.ascendMxfp8Scales],
    ["block 粒度","128 x 128","32 元素 (MX)"],
    ["标注为量化的张量",q.officialScaleTensors*2,q.ascendMxfp8],
    ["标注为 FLOAT 的张量","—",q.ascendFloat]
  ])));
  const same=el("div","card pad");
  same.innerHTML = q.sameRange
    ? "<p style='margin:0 0 8px;color:var(--gr)'>两个版本的量化范围完全一致：都是第 "+q.officialRange+" 层的路由专家，第 "+q.officialBf16.join(", ")+" 层保持 BF16。</p>"
    : "<p style='margin:0 0 8px;color:var(--am)'>两个版本的量化范围不同，见上表。</p>";
  same.innerHTML += "<p style='margin:0;color:var(--dim)'>差异只在量化格式：官方是 128x128 block 的 FP8 e4m3，昇腾是 32 元素 block 的 MXFP8。注意力、共享专家、稠密 FFN、embed/lm_head、视觉塔在两个版本里都是 BF16。</p>";
  v.appendChild(sec("结论",same));
  const prov=el("div","card pad");
  [["官方 FP8","modelscope.cn/models/stepfun-ai/Step-5-Preview","model.safetensors.index.json 中 weight_scale_inv 的存在性 + 分片 header 的 dtype"],
   ["昇腾适配版","modelscope.cn/models/Eco-Tech/Step-5-Preview-w8a8-mxfp8","quant_model_description.json 逐张量标注 + quant_model_weights.safetensors.index.json"]].forEach(([a,b,c])=>{
    const r=el("div","bind"); r.appendChild(el("div","bind-l",a)); r.appendChild(el("div","bind-n",b));
    r.appendChild(el("div","bind-f",c)); prov.appendChild(r);
  });
  v.appendChild(sec("数据来源",prov));
  return v;
}


const VIEWS = { overview:viewOverview, atlas:renderAtlas, attention:viewAttention, moe:viewMoE, vision:viewVision, quant:viewQuant };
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




