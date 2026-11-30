# NeuroLM / MiniMind

[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow.svg)](https://huggingface.co/zxcAsD01/NeuroLM)

**中文递归语言模型研究：三状态皮层神经元 + 海马启发的增量记忆。**

[GitHub 代码](https://github.com/zxcAsD01-d/Neurosim-GPU/tree/main/llm/neurolm) ·
[Hugging Face 权重](https://huggingface.co/zxcAsD01/NeuroLM) ·
[语言模型路线导航](../README.md) · [全仓库导航](../../PROJECTS.md)

本目录整理自 2026-11-29 至 2026-11-30 的 NeuroLM / MiniMind 实验。
它是独立安装的 `neurolm-recurrent` 包；与仓库原有 Qwen3 前后层夹持神经核的 Cortex-LM 是不同路线。
当前模型没有 Transformer self-attention 或 KV cache；每个 token 更新固定大小递归状态。
“皮层”“海马”“NMDA”是结构与方程的启发命名，**不代表经过生物校准的人脑仿真，也没有自主思考的验证证据**。

## 快速开始

推荐 Linux、Python ≥3.10、CUDA 版 PyTorch；实际发布核验在 NVIDIA RTX 5090 上进行。
CPU 提供慢速 PyTorch 参考和增量推理，适合小规模核对。此路线的 Triton 训练未在 ROCm/Windows 上验证；主仓库引擎的 ROCm 支持不自动适用于这里。

从仓库根目录执行：

~~~bash
git clone https://github.com/zxcAsD01-d/Neurosim-GPU.git
cd Neurosim-GPU
python -m venv .venv
source .venv/bin/activate
# 先根据自己的 CUDA 环境安装对应的 PyTorch。
python -m pip install -e './llm/neurolm[cuda]'
python llm/neurolm/scripts/download_weights.py --variant chat-hq --output-dir weights
python -m neurolm.chat --model weights/chat-hq --device cuda --prompt '你好'
~~~

默认下载原 HQ 主权重，约 149 MiB；模型输出仍可能重复、跑题或错误。
不使用 CUDA 时去掉安装选项 `[cuda]`，推理指定 `--device cpu`。
交互会话执行 `python -m neurolm.chat --model weights/chat-hq --device cuda`；每轮只编码新输入，保留内部状态，`/reset` 清空状态。

只下载、不安装 PyTorch，也可以：

~~~bash
python -m pip install 'huggingface_hub>=0.27'
python llm/neurolm/scripts/download_weights.py --list
python llm/neurolm/scripts/download_weights.py --variant memory-v2-latest
~~~

下载器固定 Hugging Face 提交版本，逐文件校验 SHA256；校验失败会报错。
权重是 `Safetensors + config.json`，不要求 `trust_remote_code`。
这是自定义架构，需使用本项目加载器，不能直接用 `AutoModelForCausalLM` 加载。

## 当前架构

~~~mermaid
flowchart LR
    A[新增 token] --> B[16K BPE / 1024 维 embedding]
    B --> C[12 个皮层带 / 每带 512 单元]
    C --> D[4 个海马记忆单元]
    D --> E[RMSNorm / 共享 embedding 反向读出]
    E --> F[下一个 token]
    C <--> G[soma / dendrite / adaptation 状态]
    D <--> H[CA3 记忆矩阵 / 因果卷积缓冲]
~~~

| 项目 | HQ 主权重 / memory-v2 |
|---|---|
| 可训练参数 | 77,721,665，约 77.72M |
| 分词 | 16,384 词表，ByteLevel BPE |
| 共享总线 | 1,024 维；输入 embedding 与输出词表投影共享权重 |
| 皮层 | 12 × 512 = 6,144 个三状态单元，带内门控线性混合 |
| 海马 | 4 × 512 = 2,048 个功能单元；每单元 8 heads × 64 维 |
| 时序记忆 | 皮层三状态 + 海马衰减 Delta Rule 矩阵 + q/k 因果卷积缓冲 |
| 输出 | 共享词表 logits + 贪心或温度采样；不是硬阈值脉冲译码 |

按源码计数的“8,192 个单元”不等于 8,192 个生物神经元。
皮层带、海马单元当前按顺序处理；海马的递归主要在内部记忆矩阵中，未实现跨 token 任意图重连。
3D 坐标已保存，但 `migrate_3d` 只更新坐标元数据，没有使前向连接随几何变化。
详见 [架构和状态](docs/ARCHITECTURE.md)。

## 权重选择

[完整清单、大小和 SHA256](src/neurolm/assets/weights.json)包含 14 份阶段快照。
不发布 smoke 测试快照，不把历史所有阶段混称为“最佳模型”。

| 名称 | 定位 |
|---|---|
| `chat-hq` | **默认**；原 HQ 回复对齐主权重 |
| `language-base` | 12 带皮层 + 4 海马，回复对齐前基线 |
| `memory-v3.1-best` | 实验；1,200 步，跨块状态与梯度续接；精确数字及可靠 16K/32K 记忆仍未解决 |
| `memory-v2-best` | 实验；600 步，按旧小样本指标选出 |
| `memory-v2-latest` | 实验；3,600 步，未替换主模型 |
| `memory-v1-latest` | 历史实验；回放采样存在已知缺陷 |
| `cortex-*`、`sft-*`、`qq-aligned`、`cortico-hippocampal` | 历史基线，架构规模可能不同 |

下载全部阶段使用 `--all`，需要约 1.9 GiB 磁盘空间，缓存和副本会额外占用空间。
所有公开快照只含模型权重和配置，**不含优化器、RNG 或运行中的记忆状态**，不能用于精确恢复原训练轨迹。

下载新的 v3.1 实验权重前先更新代码；此变体保留 BF16/FP32 混合张量和 FP32 海马参数，模型文件约 168.5 MiB：

~~~bash
git pull --ff-only
python -m pip install -e './llm/neurolm[cuda]'
python llm/neurolm/scripts/download_weights.py --variant memory-v3.1-best
python -m neurolm.chat --model weights/memory-v3.1-best --device cuda --prompt '你好'
~~~

CPU 去掉 `[cuda]` 并使用 `--device cpu`。CUDA CLI 已启用 BF16 autocast；直接调用底层推理 API 时也应置于相同的 autocast 上下文。
导出、下载校验和加载复核见 [v3.1 发布验证](reports/memory_v31_release_validation.json)。

## 评测结果与限制

同数据切片、同样本和同响应掩码，PPL 越低越好：

| 权重 | PT256 PPL | QQ512 PPL | 完整 PT2048 PPL | HQ 回复 PPL（512 样本） |
|---|---:|---:|---:|---:|
| 原 HQ 主权重 | 37.90 | 95.56 | **21.44** | **115.85** |
| memory-v1-latest | 44.62 | 13.93 | 27.27 | 174.88 |
| memory-v2-best | 31.53 | 14.06 | 25.17 | 171.28 |
| memory-v2-latest | **30.70** | 14.25 | 25.28 | 172.46 |

QQ 连续文本 PPL 的下降没有转化为全面语言能力提升；记忆续训后通用预训练和 HQ 回复指标退化。
不同列的评测口径不同，不能用 PT256 与 PT2048 相互比较。

memory-v2-latest 的真正逐 token 两实体回忆诊断，每长度 16 个样本、8 组改值配对：

| 长度 | 完整暗号命中 | 主体命中 | 提问前清空海马后的主体命中 |
|---:|---:|---:|---:|
| 256 | 0/16 | 8/16 | 1/16 |
| 1,024 | 1/16 | 9/16 | 1/16 |
| 4,096 | 0/16 | 9/16 | 1/16 |

1,024 token 的答案平均 NLL：完整状态 1.034，清空海马 1.965。
结果支持内部海马状态承载部分信息，**不支持可靠长程精确记忆**。
这些已发布权重对应的原训练在每个独立的 1,024-token 样本开始时清空状态。
新增 [Memory v3 研究续训](docs/MEMORY_V3.md)支持同一长样本内的跨块状态与梯度续接，尚未替换默认权重。
v3.1 已完成 1,200 步：固定协议的 PT512/HQ 回复 PPL 为 35.18/111.39（原 HQ 为 41.28/112.84）。独立测试中，4K 前缀的物品子串命中为 56/96，清空海马后为 10/96；完整暗号为 0/96，不能当作精确问答成功，16K/32K 记忆仍不可靠。

完整协议、历史错误与复现边界见 [评测说明](docs/RESULTS.md)、
[汇总 JSON](reports/verified_evaluation.json)和[训练记录](reports/run_provenance.json)。

## 训练、评测与开发

- [训练阶段、数据格式、可运行入口](docs/TRAINING.md)
- [Memory v3：连续状态、精确问答与长上下文](docs/MEMORY_V3.md)
- [数据来源和隐私边界](docs/DATA.md)
- [发布整理与验证](docs/RELEASE.md)
- [独立 MIT 许可证](LICENSE)

~~~bash
python -m unittest discover -s llm/neurolm/tests -v
python -m neurolm.experiments.train_hippocampal_incremental_v2_20261130 --help
python scripts/check_links.py
~~~

`experiments/` 保留这条路线的各阶段训练、SFT、生成诊断和记忆消融代码；发布版只做包化、路径配置、安全加载、已知学习率错误修正及输入错误提示。
原始私人聊天、token 缓存和私有回复样本不随代码或模型库公开，因此无法仅凭本仓库精确复现私人数据指标。

## 许可与来源

本目录原创代码、文档以及此次在 Hugging Face 发布的本路线权重按 **MIT** 发布。
主仓库引擎和旧 Cortex-LM 仍按各自原有许可处理，见 [许可范围](../../LICENSING.md)。
依赖与训练数据保留各自权利；模型权重许可不重新授权训练语料。
分词器由本路线在 MiniMind 预训练文本上训练，未打包 Qwen3/MiniMind 模型的参数；
MiniMind 相关语料来源见 [数据说明](docs/DATA.md)。
