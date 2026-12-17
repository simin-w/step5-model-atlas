# Model Atlas · Step-5-Preview

Step-5-Preview 的逐层算子拓扑图。节点分张量 / 权重 / 算子 / 可展开复合块四类，残差走左侧旁路。所有形状与键名来自实测 checkpoint。

## 打开

双击 `index.html`（数据内联，无需服务器）。

```bash
python -m http.server 8765 --directory .
```

## 六个架构类

| 类 | 层数 | 成员 |
| --- | --- | --- |
| 稠密 FFN · 滑窗 | 3 | L0-2 |
| MoE · DSA 稀疏 · FP8 | 22 | L3,7,...,87 |
| MoE · 滑窗 · FP8 | 63 | 其余 MoE 层 |
| MoE · 滑窗 · BF16 | 3 | L88-90 |
| 稠密 FFN · DSA 稀疏 | 1 | L91 |
| MTP 预测头 | 3 | L92-94 |

同架构的层共用一张拓扑；选中后展开成员编号，点任意编号看该层真实权重。

## 三层钻取

顶层只有 7 个主节点：`X 张量 → 注意力子层 → (+) → U 张量 → 前馈子层 → (+) → Y 张量`。

| 复合块 | 展开后 |
| --- | --- |
| 注意力子层 | 输入 Norm → QKV 复合块 → 注意力 → 门控复合块 |
| 前馈子层 | 后置 Norm → MoE 复合块 / 稠密 FFN |
| QKV 投影 + Norm + RoPE | Q/K/V 三分支，Q/K 各自 RMSNorm，Partial RoPE，V 直通 |
| DSA 索引器 | 四路投影 → 归一化 → 区域压缩 → 加权 ReLU 打分 → Top-512 |
| 逐头门控 + 输出投影 | g_proj → sigmoid 门控 → o_proj |
| MoE 块 | router → experts，shared expert 并行 |

面包屑逐级可点回跳，鼠标悬停节点弹出完整公式浮层。

## 图的读法

| 节点 | 外观 |
| --- | --- |
| TENSOR | 灰色虚线框 |
| WEIGHT | 琥珀虚线框，琥珀虚线连到算子 |
| OPERATOR | 绿色实线框 |
| 可展开 ⊕ | 紫/绿/琥珀填充 |
| + 圆圈 | FP32 残差相加 |

连线：绿实线=主数据流，灰虚线=残差旁路，琥珀虚线=权重输入，紫虚线=分支。

形状双轨：图上标符号 `[B, S, H]`，详情面板同时给符号与实际 `[B, S, 4096]`。TP1/4/8 切换时符号不变、实际按分片重算。

## 详情面板

三个 Tab：**I/O + 权重**（输入/输出绑定，含符号 shape、实际 shape、来源 shard、参数量）、**公式**、**代码**（官方参考实现 + vllm-ascend 真实片段，带路径行号）。右上角 × 可关闭面板。

## 视图

概览 / 逐层图谱 / 注意力 / 专家路由 / 视觉塔 / 量化地图。快捷键 `↑↓` 或 `k/j` 翻层。

量化地图支持两个数据源切换，判据各自独立：

- 官方 FP8：`stepfun-ai/Step-5-Preview`，看 `weight_scale_inv` 是否存在
- 昇腾适配版：`Eco-Tech/Step-5-Preview-w8a8-mxfp8`，看 `quant_model_description.json` 逐张量标注

两者结论一致：第 3~87 层路由专家量化，第 88~90 层保持 BF16。

## 构建与校验

```bash
python build_data.py     # 实测数据 -> assets/data.js
python extract_code.py   # 真实代码片段 -> assets/code.js
python assemble.py       # 四个源片段 -> assets/app.js
node smoke_test.js       # 渲染 + 覆盖率 + 拓扑 + 连线几何
node audit_data.js       # 独立审计：data.js 对照原始 checkpoint 元数据
```

源片段：`_core.js`（算子与拓扑）、`_atlas.js`（渲染与详情）、`_views.js`（其他视图）、`_boot.js`（导航启动）。

`smoke_test.js` 检查：6 视图 + 95 层 + TP1/4/8 + 3 Tab 渲染；张量 0 孤儿 0 重复；6 架构类 + 6 子图拓扑合法；连线 0 交叉；量化两源各 95 格。

`audit_data.js` 检查：层数、架构类划分、逐层张量键与 index 一致、实测 shape 与 header 一致、FP8 判定与 scale 存在性一致、昇腾标注与 description 一致、张量总数、无冗余数据。

## 发布

纯静态，推到 GitHub 后 Settings → Pages 选 main / root 即可。数据来源与代码引用许可见 `NOTICE.md`。
