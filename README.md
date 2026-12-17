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

## 图的读法

| 节点 | 外观 | 含义 |
| --- | --- | --- |
| TENSOR | 灰色虚线框 | 数据张量，标注 shape |
| WEIGHT | 琥珀虚线框 | 权重键，琥珀虚线连到算子 |
| OPERATOR | 绿色实线框 | 计算节点 |
| 可展开 ⊕ | 紫/绿/琥珀填充 | 复合块，点击进子图层 |
| + 圆圈 | 绿色圆形 | FP32 残差相加 |
| STATE | 蓝色虚线框 | KV cache 等运行时状态 |

连线：绿实线=主数据流，灰虚线=残差旁路，琥珀虚线=权重输入，紫虚线=分支，蓝点线=状态读写。

四个复合块：QKV 投影+Norm+RoPE（展开见 Q/K/V 三分支）、DSA 索引器、逐头门控+输出投影、MoE 块。

## 详情面板三个 Tab

- **I/O + 权重**：输入绑定（上游张量 / 权重，给符号 shape、实际 shape、来源 shard、参数量）与输出绑定
- **公式**：数学定义 + 本层参数（RoPE 跨度、theta、窗口、专家精度）
- **代码**：官方参考实现与 vllm-ascend 实现的真实片段，带路径行号

鼠标悬停节点弹出完整公式浮层。

## 其他视图

概览 / 注意力 / 专家路由 / 视觉塔 / 量化地图。快捷键 `↑↓` 或 `k/j` 翻层，TP1/4/8 实时重算分片形状。

## 构建

```bash
python build_data.py     # 实测数据 -> assets/data.js
python extract_code.py   # 真实代码片段 -> assets/code.js
python assemble.py       # 四个源片段 -> assets/app.js
node smoke_test.js       # 渲染 + 覆盖率 + 拓扑 + 连线几何
```

源片段：`_core.js`（算子与拓扑）、`_atlas.js`（渲染与详情）、`_views.js`（其他视图）、`_boot.js`（导航启动）。

## 校验

1. 6 视图 + 95 层 + 3 种 TP + 3 个 Tab 渲染无异常
2. 张量归属 0 孤儿 0 重复
3. 6 个架构类 + 4 个子图：节点唯一、无重叠、无悬空、无坏边
4. 连线几何：0 处穿过无关节点

## 发布

纯静态，推到 GitHub 后 Settings → Pages 选 main / root 即可。数据来源与代码引用许可见 `NOTICE.md`。
