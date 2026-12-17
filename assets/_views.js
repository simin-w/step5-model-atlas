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












