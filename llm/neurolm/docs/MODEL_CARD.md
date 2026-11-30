---
language:
- zh
license: mit
library_name: pytorch
tags:
- neurolm
- recurrent-language-model
- hippocampal-memory
- safetensors
- custom-architecture
pipeline_tag: text-generation
---

# NeuroLM / MiniMind

三状态皮层递归单元与海马启发快权重记忆组成的中文语言模型研究。

**代码与中文文档：[zxcAsD01-d/Neurosim-GPU · llm/neurolm](https://github.com/zxcAsD01-d/Neurosim-GPU/tree/main/llm/neurolm)**

**模型库：[zxcAsD01/NeuroLM](https://huggingface.co/zxcAsD01/NeuroLM)**

## 模型和快照

默认 `chat-hq` 为原 HQ 主权重：77,721,665 个参数，16K ByteLevel BPE，1024 维共享总线，12×512 皮层单元 + 4×512 海马功能单元。
无 Transformer self-attention 和历史 KV cache；增量推理保留皮层三状态、CA3 记忆矩阵及因果卷积缓冲。
生物名称仅表示模型设计启发，不表示真实人脑仿真或自主思考已获验证。

本库保存 13 个正式阶段快照，位于 `variants/<名称>/`。
`chat-hq` 是默认；`language-base` 是对齐前基线；`memory-v1-latest`、`memory-v2-best`、`memory-v2-latest` 是实验；其余为历史对照。
`memory-v2-best` 对应第 600 步的小样本选点，`memory-v2-latest` 为第 3600 步，均未替换原主模型。
完整文件、原快照哈希与 SHA256 见 `weights.json`。仅有权重、配置、分词器与许可，不含数据和优化器/RNG。

## 下载和运行

~~~bash
git clone https://github.com/zxcAsD01-d/Neurosim-GPU.git
cd Neurosim-GPU
# 先安装适合当前硬件的 PyTorch。
python -m pip install -e './llm/neurolm[cuda]'
python llm/neurolm/scripts/download_weights.py --variant chat-hq
python -m neurolm.chat --model weights/chat-hq --device cuda --prompt '你好'
~~~

推荐 Linux/CUDA；CPU 可去掉 `[cuda]` 并使用 `--device cpu`，速度较慢。
这是自定义 PyTorch 架构，使用项目加载器；不是直接 `AutoModelForCausalLM.from_pretrained` 模型库。
下载器固定提交版本并校验 SHA256；所有参数均为 Safetensors，不要求执行远程自定义代码。
交互模式只消费本轮新输入，`/reset` 才清空内部状态。

## 同口径结果

PPL 越低越好；不同列采用不同协议，不可跨列比较。

| 权重 | PT256 | QQ512 | 完整 PT2048 | HQ 回复 PPL（512 样本） |
|---|---:|---:|---:|---:|
| chat-hq | 37.90 | 95.56 | **21.44** | **115.85** |
| memory-v1-latest | 44.62 | 13.93 | 27.27 | 174.88 |
| memory-v2-best | 31.53 | 14.06 | 25.17 | 171.28 |
| memory-v2-latest | 30.70 | 14.25 | 25.28 | 172.46 |

记忆续训后的 QQ 连续文本 PPL 下降，但通用语言和 HQ 回复指标退化，不能描述为全面能力提升。
真正逐 token 的 16 样本诊断中，256/1024/4096 token 的完整暗号命中为 0/16、1/16、0/16；
主体命中为 8/16、9/16、9/16，提问前清空海马后均为 1/16。
支持状态保留部分信息，尚不支持可靠长程精确记忆。

## 训练及限制

MiniMind 相关文本预训练/SFT，加本地聊天和回复对齐、合成记忆任务。
原始聊天与数据缓存不公开，不能从本库完整复现私人数据指标。
历史 v1 有 PT/SFT 回放采样缺陷；原 v1/v2 有皮层学习率重复缩放，GitHub 发布脚本已经修正该缩放，但权重未重训。
训练在独立 1024-token 样本之间重置状态，没有跨样本状态续接。
3D 坐标为元数据，尚不改变前向拓扑；未集成任意图的断裂重连机制。
模型未经完整隐私泄漏审计，可能记忆/生成训练内容；不能视为可靠助手。
详见 GitHub 的训练、评测和数据说明。

## 许可

本次发布的本路线权重与对应原创代码按 **MIT** 发布，许可原文见本库 `LICENSE`。
主仓库引擎和旧 Cortex-LM 的许可范围不同，不能用本模型的 MIT 标签覆盖整个代码仓库。
训练语料和依赖保留各自权利；MIT 不重新授权第三方训练数据。
