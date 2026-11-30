# 训练与评测

## 环境与路径

先按 [README](../README.md) 安装独立包；GPU 训练需要 Linux/CUDA、PyTorch 和 Triton。
历史脚本已改为包内导入，不再依赖服务器的绝对路径或 kev/NVFP4 工程。

| 环境变量 | 含义 | 默认值 |
|---|---|---|
| `NEUROLM_WORK_DIR` | token 缓存、历史 .pt 快照和训练输出根目录 | `runs/neurolm` |
| `NEUROLM_PRIVATE_DATA_DIR` | 自行取得授权的原始聊天 JSONL.GZ 所在目录 | `data/private` |
| `NEUROLM_WEIGHTS_DIR` | 下载的 Safetensors 变体目录 | `weights` |
| `NEUROLM_SOURCE_CHECKPOINT` | 记忆 v1/v2 的起始 .pt 或 Safetensors 目录 | 各脚本历史阶段默认值 |
| `NEUROLM_TOKENIZER` | 自定义 tokenizer JSON | 包内 16K tokenizer |
| `NVIDIA_SMI` | 可选 nvidia-smi 可执行文件路径 | PATH 查找 |

相对路径以运行命令时的工作目录为基准。先创建输出根目录。
仅缺失的旧权重文件名会映射到下载清单里的对应变体；同名本地文件优先读取。
PyTorch 本地快照采用 `weights_only=True` 加载，禁止通过脚本降级为任意 pickle 执行。

## 各阶段入口

统一使用 `python -m neurolm.experiments.<模块名>` 运行。
以下保留研究阶段的超参数与顺序；不是一个已经封装好的端到端训练产品。

| 模块 | 阶段 |
|---|---|
| `train_sim_connectome_minimind` | 初期连接图基线、训练 16K tokenizer、构建 tokens 缓存 |
| `train_spatial_neurogenesis_lm` | 三状态皮层带预训练与扩容 |
| `continue_spatial_neurogenesis`、`continue_epoch2_epoch3` | 皮层续训 |
| `sft_compare_mode1_mode2` | 两种 SFT 方式对照 |
| `train_long_memory_and_qq_groupchat` | 长文本/群聊实验 |
| `train_hippocampal_neurogenesis` | 海马模块挂载及扩容 |
| `train_full_human_scale` | 长文本与回复对齐前的皮层—海马训练 |
| `finetune_qq_80k_alignment`、`finetune_qq_hq_3epoch` | 回复对齐 |
| `train_hippocampal_incremental_v2_20261130` | 历史记忆 v2 续训入口，已修正学习率重复缩放 |
| `train_memory_v3` | 新研究入口：跨块状态和梯度续接、固定皮层、语言回放与教师约束；见 [Memory v3](MEMORY_V3.md) |
| `verify_memory` | 同口径语言评测与真正逐 token 状态消融 |
| `chat_and_tick_analysis` | 历史生成/活动诊断 |

`train_hippocampal_incremental_20261130` 为 v1 历史对照，不推荐新训练使用。
v1 的 microbatch 模式重复导致 PT/SFT 回放缺失；v2 使用偏移轮换修复。
旧脚本函数名 `eval_niah_o1` 实际重复计算完整前缀，不能当作增量状态证据；真正的逐 token 检查在 `verify_memory`。

## 续训所需数据

在工作目录准备以下使用**同一分词器**编码的本地数据，均不随发布提供：

| 文件 | 格式 |
|---|---|
| `tokens_200m_16k.npy` | 一维 uint16 预训练 token 流；按 98%/2% 切分 |
| `sft_tokens_16k.npy` | 一维 uint16 SFT token 流 |
| `qq_puretext_train_16k.npy`、`qq_puretext_val_16k.npy` | 已隔离训练/验证的 token 流 |
| `pretrain_full_16k.bin`、`pretrain_full_16k.meta.json` | 额外完整 PT2048 评测；元数据含 `n_tokens` |
| `qq_hq_substance_align_samples.pt` | 额外 HQ 回复评测，含 `val` 样本及响应掩码 |

前四类训练流长度必须大于采样序列长度，token ID 必须在 0–16383。
可使用自己有权使用的文本，或由阶段脚本生成缓存；数据格式细节见各构建函数。
若 QQ token 缓存不存在，历史构建器会尝试读取私有目录的 `texts_clean.jsonl.gz`。
不要用原来的私人聊天补充公开仓库。

## 最小 GPU 续训验证

从仓库根目录执行，示例只跑两个优化步，验证执行路径；不会自动开启大规模训练：

~~~bash
python llm/neurolm/scripts/download_weights.py --variant chat-hq
mkdir -p runs/neurolm
export NEUROLM_WORK_DIR="$PWD/runs/neurolm"
export NEUROLM_WEIGHTS_DIR="$PWD/weights"
export NEUROLM_SOURCE_CHECKPOINT="$PWD/weights/chat-hq"
# 先按上表准备本地 token 流。
python -m neurolm.experiments.train_hippocampal_incremental_v2_20261130 --smoke
~~~

正式参数示例为 `--steps 3600 --batch-size 2 --grad-accum 6 --seq-len 1024`。
显存检查是间歇采样的整卡用量，不是硬性 GPU 显存限额；batch/序列长度应按实际硬件调小。
上述 v1/v2 在每个独立训练样本重置状态；文件名中的 incremental 不表示跨样本状态续接已经实现。
新增 v3 已实现同一长样本内的跨块状态与梯度续接，独立故事之间仍重置；命令、过程结果和限制见 [研究记录](MEMORY_V3.md)。

## 学习率与历史结果

2026-11-30 已执行的旧 v1/v2 曾重复乘皮层缩放因子：v1 皮层实际峰值 1.8e-5，v2 为 9e-6；v2 海马为 4e-4。
本发布版修正为基础海马学习率 × 每组比例 × 调度系数，v2 皮层配置峰值为 6e-5。
**此次权重没有重新训练**，评测表仍对应旧权重；公开脚本不承诺逐步重现旧轨迹。
原执行脚本 SHA256 见 [来源哈希](../reports/source_hashes.json)和[训练记录](../reports/run_provenance.json)。

## 统一评测

准备上表的验证数据并下载 `chat-hq`、`memory-v1-latest`、`memory-v2-best`、`memory-v2-latest` 后：

~~~bash
export NEUROLM_WORK_DIR="$PWD/runs/neurolm"
export NEUROLM_WEIGHTS_DIR="$PWD/weights"
python -m neurolm.experiments.verify_memory
~~~

会在工作目录下写入评测报告。仅有公开权重无法重建不公开的数据指标；替换数据后必须另报数据和协议，不能沿用原表。
