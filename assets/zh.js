window.ZH = {
  brand: "Model Atlas",
  tagline: "Step-5-Preview 逐层算子图谱 · 形状与权重均来自实测 checkpoint",
  nav: { overview: "概览", atlas: "逐层图谱", attention: "注意力", moe: "专家路由", vision: "视觉塔", quant: "量化地图" },
  ui: { search: "搜索权重键名…", layer: "层", tensors: "个张量", verified: "实测", derived: "推导", formula: "数学定义", input: "输入", output: "输出", weights: "权重键", code: "代码位置", note: "说明", pick: "点击算子查看详情", tp: "张量并行", all: "全部", dense: "稠密", moe: "专家", mtp: "预测头", sliding: "滑窗", full: "稀疏", noresult: "没有匹配的层或张量" },
  kinds: { dense: "稠密 FFN 层", moe: "MoE 层", mtp: "MTP 多令牌预测层" },
  attnKind: { sliding_attention: "滑动窗口注意力", full_attention: "DSA 稀疏注意力" }
};
window.ZH.ops = {
  input_norm: { t: "输入 RMSNorm", d: "在 FP32 残差流上做归一化，再转成 BF16 喂给矩阵乘。残差本身不在这里相加。" },
  qkv: { t: "Q/K/V 投影", d: "64 个 Q head、4 组 KV，每头 192 维。发布权重是三个独立矩阵，运行时可打包成一次融合 GEMM。" },
  qk_rope: { t: "QK-Norm + RoPE", d: "逐头 RMSNorm 后加旋转位置编码。滑窗层转全部 192 维、theta=1e4；稀疏层只转前 64 维、theta=1e7。" },
  idx_proj: { t: "索引器投影", d: "DSA 专用。从 hidden 直接投影出 16 头×256 的 q、单头 256 的 k 与 z、以及 16 个逐头权重 w。" },
  idx_norm: { t: "索引器归一化 + RoPE", d: "q 用 RMSNorm、k 用 LayerNorm，前 32 维加 RoPE。这条通路独立于主注意力。" },
  summary: { t: "区域摘要更新", d: "每 8 个 token 压成 1 个摘要向量：对 z 按维度做 softmax 得到权重，再对 k 加权求和。这是运行时状态，不是权重。" },
  score: { t: "加权 ReLU 打分", d: "score = sum_h relu(q_h · summary) * w_h。ReLU 在求和内部，所以各头不能折叠成一次矩阵乘。" },
  topk: { t: "Top-512 区域选择", d: "每个 query 选 512 个区域，再补上当前区域，因此最多访问约 4104 个 token。" },
  sparse_attn: { t: "稀疏 GQA 注意力", d: "只对选中的区域做精确 softmax。稀疏的是访问集合，不是块内数学。" },
  sliding_attn: { t: "滑动窗口注意力", d: "固定回看 512 个 token，KV 用环形缓冲，容量与上下文长度无关。" },
  gate_o: { t: "逐头门控 + 输出投影", d: "先对每个 head 做 sigmoid 门控，再走 o_proj。门控在投影之前，可以整体压制某个头。" },
  add_norm: { t: "残差相加 + 后置 Norm", d: "注意力输出以 FP32 加回残差流，再做 post-attention 归一化。" },
  router: { t: "专家路由", d: "sigmoid 打分，加 bias 只用于选择；选中后减去 bias、归一化，再统一乘 3.0。" },
  experts: { t: "路由专家计算", d: "352 选 8。每专家 1536 隐层，SwiGLU 带 7.0 截断。第 3~87 层为 FP8，88~90 层保持 BF16。" },
  shared: { t: "共享专家", d: "所有 token 都走，不参与竞争。与路由结果在 FP32 相加后做一次 all-reduce。" },
  dense_mlp: { t: "稠密 SwiGLU", d: "13824 隐层，只有第 0~2 层与第 91 层使用。" },
  mtp_fuse: { t: "MTP 输入融合", d: "把上一 token 的 embedding 与 hidden 各自归一化后拼接，再用 eh_proj 投影回 4096。" },
  mtp_head: { t: "共享输出头", d: "MTP 自带的 norm 与词表投影，用于一次预测多个后续 token。" }
};
Object.assign(window.ZH.ops, {
  add_attn: { t: "残差相加 (FP32)", d: "注意力输出以 FP32 加回残差流。这一步只做加法，不做归一化——执行上可与下一步融合，但数学上是两个节点。" },
  post_norm: { t: "后置 RMSNorm", d: "对更新后的残差做归一化，输出 BF16 喂给 FFN。" },
  merge_ff: { t: "FFN 合并 + 残差", d: "路由专家与共享专家的局部结果先在 FP32 相加，做一次 all-reduce，再加回残差流。" },
  kv_cache: { t: "KV Cache", d: "运行时状态，不是权重。滑窗层是 512 槽环形缓冲；稀疏层保存全长 K/V 与区域摘要。" },
  res_in: { t: "残差输入 r", d: "进入本层的 FP32 残差流，沿左侧旁路直达两个相加节点。" },
  res_out: { t: "残差输出 r'", d: "本层输出的 FP32 残差流，进入下一层。" }
});
window.ZH.groups = {
  title: "架构类",
  hint: "同架构的层已合并；点开可跳到任意成员层",
  members: "成员层",
  same: "层共用同一套算子拓扑",
  topo: "算子拓扑",
  legend: { main: "主路径", residual: "残差旁路", branch: "分支", state: "运行时状态" }
};
window.ZH.groupName = function(g){
  if(g.kind==="mtp") return "MTP 预测头";
  const f = g.attn==="full_attention" ? "DSA 稀疏" : "滑窗 512";
  const m = g.kind==="moe" ? ("MoE · 专家 " + g.expertDtype) : "稠密 FFN";
  return m + " · " + f;
};
Object.assign(window.ZH.ops, {
  qkv_rope: { t: "QKV 投影 + Norm + RoPE", d: "复合块：三条投影分支，Q/K 各走自己的 RMSNorm 再旋转，V 直通。点开看内部三分支。" },
  dsa_indexer: { t: "DSA 索引器", d: "复合块：四路投影 → 归一化 → 区域压缩 → 加权 ReLU 打分 → Top-512 选择。点开看内部流水。" },
  moe_block: { t: "MoE 块", d: "复合块：路由打分选 8 个专家，与共享专家并行计算。点开看内部。" },
  q_proj: { t: "Q 投影", d: "64 个 head × 192 维 = 12288 输出通道。" },
  k_proj: { t: "K 投影", d: "4 组 KV × 192 = 768 通道，被 16 个 Q head 共享。" },
  v_proj: { t: "V 投影", d: "与 K 同形状，不做 norm 也不加 RoPE，直通注意力。" },
  q_norm: { t: "Q RMSNorm", d: "归一化轴只有 head_dim=192，逐 head 独立。" },
  k_norm: { t: "K RMSNorm", d: "与 Q 各自一份权重，不共享。" },
  rope_apply: { t: "Partial RoPE", d: "滑窗层转全部 192 维、theta=1e4；稀疏层只转前 64 维、theta=1e7。" },
  idx_q: { t: "索引 Q 投影", d: "16 头 × 256，从 hidden 直接投影（不走主 Q 通路）。" },
  idx_k: { t: "索引 K 投影", d: "单头 MQA，256 维，跨所有 provider group 共享。" },
  idx_z: { t: "索引 Z 投影", d: "Step-5 独有。用于区域压缩的逐维 softmax 权重，GLM/DeepSeek 没有这一路。" },
  idx_w: { t: "逐头权重投影", d: "输出 16 个有符号标量，作为各 head 打分的加权系数。" },
  idx_qnorm: { t: "索引 Q RMSNorm", d: "256 维 RMSNorm，之后前 32 维加 RoPE。" },
  idx_knorm: { t: "索引 K LayerNorm", d: "注意是 LayerNorm（带 bias），与 Q 的 RMSNorm 不同。" },
  gate_proj: { t: "门控投影 g_proj", d: "从 hidden 投影出每个 head 一个标量，TP4 下本卡 16 个。" },
  gate_apply: { t: "逐头 sigmoid 门控", d: "sigmoid 后先舍入到 BF16 再乘注意力输出——这一步决定了能否与参考实现逐位对齐。" },
  o_proj: { t: "输出投影 o_proj", d: "RowParallelLinear，本卡只算局部结果，归约由模型侧决定。" },
  sub_in: { t: "输入", d: "来自上游节点。" },
  sub_out: { t: "输出", d: "回到上层拓扑。" },
  out_q: { t: "Q 输出", d: "旋转后的 Q，送入注意力。" },
  out_k: { t: "K 输出", d: "旋转后的 K，写入 KV cache。" },
  out_v: { t: "V 输出", d: "未归一化未旋转，直接写入 KV cache。" }
});
window.ZH.ui.expand = "点开";
window.ZH.ui.back = "返回上层";
window.ZH.ui.codeRef = "参考实现";
window.ZH.ui.codeVa = "vllm-ascend 实现";
window.ZH.ui.drillHint = "带 ⊕ 的节点是复合块，点击进入子图层";

Object.assign(window.ZH.ops, {
  attn_sub: { t: "注意力子层", d: "输入归一化 → QKV 投影与 RoPE → 注意力 → 逐头门控与输出投影。四个阶段打包成一个块，点开逐层展开。" },
  ffn_sub: { t: "前馈子层", d: "后置归一化 → MoE（路由专家 + 共享专家）或稠密 FFN。点开看内部。" },
  add1: { t: "残差相加", d: "注意力子层输出以 FP32 加回残差流。" },
  add2: { t: "残差相加", d: "前馈子层输出以 FP32 加回残差流，得到本层输出。" },
  t_in: { t: "X · 层输入", d: "进入本层的 FP32 残差流，符号形状 [B, S, H]。" },
  t_mid: { t: "U · 中间残差", d: "加上注意力输出后的残差流。" },
  t_out: { t: "Y · 层输出", d: "本层输出的残差流，送入下一层。" },
  t_x: { t: "x · 上游输入", d: "来自本子层上游节点。" },
  t_y: { t: "y · 子层输出", d: "回到上一层拓扑。" },
  t_o: { t: "o · 注意力输出", d: "门控前的注意力结果。" },
  t_idx: { t: "选中区域索引", d: "每个 query 选中的 region id，供稀疏注意力 gather KV。" }
});
