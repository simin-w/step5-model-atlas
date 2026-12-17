# 数据来源与许可说明

本站是 Step-5-Preview 的结构可视化，**不包含任何模型权重**，也不包含任何未公开的第三方代码。

## 数据来源

| 内容 | 来源 |
| --- | --- |
| 张量键名、形状、dtype | ModelScope `stepfun-ai/Step-5-Preview` 的 `config.json`、`model.safetensors.index.json` 与各分片 safetensors 头部 |
| 昇腾量化对照 | ModelScope `Eco-Tech/Step-5-Preview-w8a8-mxfp8` |
| 部署配置与精度基线 | vLLM Ascend 官方文档 Step-5-Preview 教程 |

## 代码引用

`assets/code.js` 内嵌少量源码片段用于说明算子实现，全部来自公开发布的上游项目：

- **StepFun 官方参考实现**：随 Step-5-Preview 权重仓库发布的 `inference/model.py`、`inference/kernel.py`。文件头部声明 *Includes StepFun code licensed under the Apache License, Version 2.0*；模型权重本身适用 StepFun Model License 1.0。
- **vLLM Ascend**：`vllm_ascend/...`，文件头部为 `SPDX-License-Identifier: Apache-2.0`，版权归 vLLM 项目贡献者。

引用片段仅用于技术说明与教学，不构成对原项目的再分发。使用本站前请自行确认上述许可条款。

## 本站自身

可视化前端代码（HTML/CSS/JS 与构建脚本）可自行选择许可；如需开源建议 MIT 或 Apache-2.0，并保留本说明文件。
