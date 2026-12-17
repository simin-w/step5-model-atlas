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

