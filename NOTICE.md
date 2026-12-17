# 数据来源与许可说明

本站是 Step-5-Preview 的结构可视化，**不包含任何模型权重**。

## 数据来源

| 内容 | 来源 |
| --- | --- |
| 张量键名、形状、dtype | ModelScope `stepfun-ai/Step-5-Preview` 的 config.json、model.safetensors.index.json 与各分片 safetensors 头部 |
| 昇腾量化对照 | ModelScope `Eco-Tech/Step-5-Preview-w8a8-mxfp8` |
| GLM-5 对比数据 | ModelScope `ZhipuAI/GLM-5` |
| 部署配置与精度基线 | vLLM Ascend 官方文档 Step-5-Preview 教程 |

## 代码引用

`assets/code.js` 内嵌少量源码片段用于说明算子实现，版权归原作者与许可约束：

- **StepFun 参考实现**（`inference/model.py`、`inference/kernel.py`）：随 Step-5-Preview 权重发布，适用 StepFun Model License 1.0。
- **vLLM Ascend**（`vllm_ascend/...`）：Apache License 2.0，版权归 vLLM 项目贡献者。

引用片段仅用于技术说明与教学，不构成对原项目的再分发。使用本站前请自行确认上述许可条款。

## 本站自身

可视化前端代码（HTML/CSS/JS 与构建脚本）可自行选择许可；如需开源建议 MIT 或 Apache-2.0，并保留本说明文件。
