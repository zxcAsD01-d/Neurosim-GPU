# NeuroSim GPU

[![CI](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/ci.yml/badge.svg)](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/ci.yml)
[![NeuroLM CI](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/neurolm.yml/badge.svg)](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/neurolm.yml)
[![Engine: CC BY-NC 4.0](https://img.shields.io/badge/engine-CC--BY--NC--4.0-blue.svg)](LICENSE)
[![NeuroLM: MIT](https://img.shields.io/badge/NeuroLM-MIT-green.svg)](llm/neurolm/LICENSE)
[![NeuroLM weights](https://img.shields.io/badge/NeuroLM-Hugging%20Face-yellow.svg)](https://huggingface.co/zxcAsD01/NeuroLM)

**中文** | [English](README.en.md)

**GPU 优先的神经计算研究：稀疏神经仿真引擎、NeuroLM 递归语言模型与 Label Core 情绪神经核。**

仿真引擎采用胞体＋树突分区＋慢适应，配套矩阵/PELS 传播、融合 CUDA/ROCm 推理与完整运行时状态恢复。
NeuroLM 在独立的 `llm/neurolm/` 中提供三状态皮层、海马启发记忆、增量推理、训练代码与公开权重。
Label Core 在独立的 `emotion/label_core/` 中发布仅推理代码与三份随仓库分发的权重。
各路线独立安装；引擎、Label Core 及旧 Cortex-LM 保留 CC BY-NC 4.0 范围，NeuroLM 代码、文档和本次发布权重采用 MIT。

引擎稳定版本：[v0.3.0](https://github.com/zxcAsD01-d/Neurosim-GPU/releases/tag/v0.3.0)，含统一命令行、低精度推理与局部可塑性研究组件。
本版提供[审定论文源码与复现说明](paper/local_plasticity_v030/README.md)，完整观测数据和 Python 发行包见 Release 附件。

> 仿真引擎采用未经生物数据拟合的速率代理模型，不是全脑、脉冲或多离子通道仿真。
> “最优主线”指优先采用当前已验证的完整神经核与优化实现，不意味着所有硬件、图、
> 活动率和任务上都最快。参考矩阵是数值基准，原生矩阵是 CUDA FP32 推理的首选起点；
> PELS 必须结合误差与活动率实测选择。

## 仓库导航

| 项目 | 入口 |
|---|---|
| NeuroSim-GPU 仿真引擎 | 下方快速开始与[主线指南](docs/mainline.md) |
| **NeuroLM / MiniMind（MIT）** | [中文文档与训练代码](llm/neurolm/README.md) · [Hugging Face 权重](https://huggingface.co/zxcAsD01/NeuroLM) |
| **NeuroSim Label Core（情绪神经核）** | [仅推理代码与三份 GitHub 权重](emotion/label_core/README.md) · [结果与边界](emotion/label_core/docs/RESULTS.md) |
| 旧 Cortex-LM 与其他项目 | [语言模型路线](llm/README.md) · [全仓库项目地图](PROJECTS.md) |

## 情绪神经核：NeuroSim Label Core

该路线已结档、保留维护。输入为 96D 动机／情绪／行为标签分布和 23D 事件特征，
通过实际的 NeuroSim-GPU 胞体／树突／适应三状态核递推，输出下一条 SELF 标签与发言概率。
它不直接读取文本，也不生成回复；与下方 NeuroLM 的权重和输入协议独立。

~~~bash
python -m pip install -e . -e emotion/label_core
python -m neurosim_label_core --input emotion/label_core/examples/synthetic_events.json
~~~

默认 `scale-1024`：1,024 神经元、24,070 突触、200,362 参数；同时保留 `v2-512` 和历史 `v1-512`。
**代码与权重直接在 GitHub，三份 Safetensors 共约 1.04 MiB，内含固定拓扑并校验 SHA256。**
发布目录不含训练程序或原始聊天数据；支持 CPU/CUDA FP32、批量序列和增量会话推理。
历史留群测试三头平均 Top-1 为 58.03%、发言 AUROC 为 0.7563；这是教师标签预测结果，不能当作真实情绪或文本问答能力。

[中文使用说明](emotion/label_core/README.md) · [输入协议与增量调用](emotion/label_core/README.md#119d-输入协议) ·
[历史结果与能力边界](emotion/label_core/docs/RESULTS.md) · [发布验证](emotion/label_core/reports/release_validation.json)

## NeuroLM / MiniMind：递归语言模型

当前中文语言模型路线使用固定大小的内部状态逐 token 处理输入，没有 Transformer self-attention 或历史 KV cache。
交互推理每轮只消费新增输入，历史信息由皮层三状态、海马记忆矩阵和因果卷积缓冲承载。

| 项目 | HQ 主权重 / memory-v2 架构 |
|---|---|
| 规模与分词 | 77,721,665 参数（约 77.72M）；16,384 词表，ByteLevel BPE |
| 输入与输出 | 1,024 维共享总线；输入 embedding 与输出词表投影共享权重 |
| 皮层 | 12 × 512 = 6,144 个三状态单元，维护 `soma / dendrite / adaptation` |
| 海马启发记忆 | 4 × 512 = 2,048 个功能单元；CA3 衰减 Delta Rule 矩阵与 q/k 因果卷积缓冲 |

### 下载权重并推理

推荐 Linux / NVIDIA CUDA，Python ≥3.10。从仓库根目录执行，先安装适合硬件的 PyTorch：

```bash
python -m pip install -e './llm/neurolm[cuda]'
python llm/neurolm/scripts/download_weights.py --variant chat-hq --output-dir weights
python -m neurolm.chat --model weights/chat-hq --device cuda --prompt '你好'
```

省略 `--prompt` 进入增量交互会话；`/reset` 清空内部状态，`/quit` 退出。
CPU 运行时去掉安装选项 `[cuda]`，推理使用 `--device cpu`，速度较慢。
引擎的 ROCm 支持不代表 NeuroLM 的 Triton 训练已在 ROCm 上验证。

[Hugging Face 模型库](https://huggingface.co/zxcAsD01/NeuroLM)提供 **14 份阶段快照**。
默认使用 `chat-hq`；新增 `memory-v3.1-best` 及历史 v1/v2 是记忆实验权重，未替换主模型。
下载脚本固定权重提交版本并校验 SHA256；用 `--list` 查看可用版本，详见[权重清单](llm/neurolm/src/neurolm/assets/weights.json)。

### 当前结果与边界

旧记忆 v1/v2 续训改善了部分记忆诊断，但通用语言和 HQ 回复的 PPL 退化，不能视为整体能力提升。
原 HQ 与 v1/v2 权重的训练在独立的 1,024-token 样本间重置状态；新增 [Memory v3 研究续训](llm/neurolm/docs/MEMORY_V3.md)已支持长样本内的跨块状态与梯度续接，v3.1 已作为独立实验变体发布。
新一轮 v3.1 的 1,200 步实验保住了同口径语言 PPL，并出现部分海马状态依赖的物品回忆；精确数字问答和可靠 16K/32K 记忆仍未解决。
“皮层”“海马”是生物启发命名，现有证据不支持人脑等价、自发思考或可靠长程精确记忆。
该模型尚未集成仿真引擎的任意断裂重连机制；3D 迁移目前只更新坐标元数据。

[中文文档](llm/neurolm/README.md) · [架构与增量状态](llm/neurolm/docs/ARCHITECTURE.md) ·
[训练入口](llm/neurolm/docs/TRAINING.md) · [评测结果](llm/neurolm/docs/RESULTS.md) ·
[发布验证](llm/neurolm/reports/release_validation.json) · [独立 MIT 许可](llm/neurolm/LICENSE)

## 主线包含什么

| 层次 | 当前推荐 | 契约 |
|---|---|---|
| 神经元 | `DendriticDynamics` | 胞体 `s`、有符号树突 `d`、慢适应 `a`，独立胞体/树突输入 |
| 正确性与训练 | `DendriticMatrixRuntime` | CPU/CUDA 可微参考，不丢弃传播增量 |
| GPU 推理起点 | `NativeDendriticMatrixRuntime` | 单次 CUDA/HIP kernel 完成传播和三状态更新，支持四种权重精度 |
| 事件优化 | `NativeDendriticPELSRuntime` | 两次 kernel；显式阈值，非零阈值是近似路径 |
| 事件参考 | `DendriticPELSRuntime` | 核对发射状态与持久电流；参考传播不保证事件加速 |
| 恢复与复现 | checkpoint、JSON 配置、固定 seed | 保存三状态；PELS 额外保存发射状态、电流与阈值 |

旧 `Dynamics` / `MatrixRuntime` 等点神经元 API 保持兼容，作为基线和历史实验入口，
不再是首页推荐模型。没有静默改变现有用户的方程或 checkpoint 类型。

## 快速开始：直接运行完整神经核

在当前源码 checkout 安装（仅依赖 Python ≥3.10、PyTorch ≥2.7）：

```powershell
python -m pip install -e .
python -m neurosim_gpu.simulate --steps 100 --output runs/mainline/cpu.json
```

默认 CPU、FP32、精确传播的树突矩阵参考，输出胞体/树突/适应三组状态统计。
CPU 不需要编译器；该摘要不是性能基准。

**CUDA 推理推荐起点**（需 CUDA 版 PyTorch 和本地编译工具链）：

```powershell
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --steps 1000 --output runs/mainline/cuda-matrix.json
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --propagation pels --theta 0.02 --steps 1000 --output runs/mainline/cuda-pels.json
```

Windows/NVIDIA 使用工具链助手；Linux/NVIDIA 配好 CUDA/C++ 环境后直接运行 `python -m …`。
首次 native 调用会 JIT 编译；构建失败明确报错，不会伪装为 native 成功。
`theta=0` 用于与矩阵核对；`theta>0` 不能解释为轨迹误差上界。

### AMD ROCm 快速启动（Linux）

准备好 ROCm 版 PyTorch 和不低于 PyTorch 所用版本的 HIP 工具链后，使用构建助手运行：

```bash
scripts/rocm_native_env.sh .venv-rocm/bin/python -m neurosim_gpu.simulate --device cuda --backend native --steps 1000 --output runs/mainline/rocm-matrix.json
```

ROCm 版 PyTorch 的设备参数仍写作 `cuda`。首次调用会编译 HIP 扩展；安装步骤、工具链配置和验证命令见 [AMD ROCm 构建指南](docs/native-build.md#amd-rocm-linux)。

**完整状态保存和接续**（相同图、模型、运行时类型、精度及参数）：

```powershell
python -m neurosim_gpu.simulate --steps 50 --checkpoint runs/mainline/state.pt
python -m neurosim_gpu.simulate --steps 50 --resume runs/mainline/state.pt --checkpoint runs/mainline/state.pt --output runs/mainline/resumed.json
```

相同恒定输入下等价于连续执行 100 ticks；`--steps` 是本次执行步数。
checkpoint 不保存任意外部输入发生器、训练优化器或梯度图。

### Python API

```python
import torch
from neurosim_gpu import Dynamics, DendriticDynamics, DendriticMatrixRuntime, random_topology

graph = random_topology(1000, 20_000, device="cpu", seed=0)
soma = Dynamics(torch.full((1000,), 0.72), torch.full((1000,), 0.8))
model = DendriticDynamics.from_time_constants(
    soma, dt=1.0, tau_dendrite=4.0, tau_adaptation=25.0,
    coupling=0.5, adaptation_strength=0.2,
)
runtime = DendriticMatrixRuntime(graph, model, torch.zeros(1, 1000))
for _ in range(100):
    state = runtime.step(drive=0.2, dendritic_drive=0.1)
print(state.shape, runtime.dendritic_state.mean().item(), runtime.adaptation_state.mean().item())
```

用参考运行时训练，可传入 `precision="fp16"`、`"fp8"` 或 `"nvfp4"`。原生 FP32
运行时需要梯度时会回退到参考实现，可用 `last_backend` 检查。原生压缩权重路径仅用于推理。

### FP16、FP8 与 NVFP4

```powershell
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --precision nvfp4 --steps 1000
```

FP32 仍为默认。原生矩阵在 CUDA/HIP 核内解码压缩权重，使用 FP32 乘加。参考 FP16 使用 CUDA
Half CSR 前向；ROCm 上该参考路径受 hipsparse 限制，原生 FP16 权重路径可用。FP8 和 NVFP4 使用
量化感知训练，量化后解码为 FP32 执行稀疏乘法。
各低精度路径都以 FP32 更新胞体、树突和慢适应状态。原生 PELS 仍使用 FP32。
执行路径、训练 API、实测速度和显存见[精度与测速](docs/mainline.md#precision-and-benchmarks)。

低精度的[长时程漂移核验](docs/mainline.md#long-horizon-drift)覆盖稳定驱动、慢适应撤除输入和
持续递归活动三个场景，以同后端 FP32 为基准，分别检查胞体、树突与适应状态。默认协议为
100,000 tick、三个图种子；tick 不代表生物毫秒，采样峰值也不是逐步误差上界。

## 主线仿真对照

![主线神经元在持续输入和撤去输入后的六面板活动对照](results/compartmental_brainwaves.png)

采用 v0.2.0 的 CUDA 原生矩阵内核，在同一张含 1,024 个神经元、20,295 条边的图上预热 512 步，
再从相同的三状态出发，分别持续施加合成输入和同时撤去胞体与树突输入，各记录 4,096 步。
最后 512 步的平均胞体活动分别为 0.16593 和 0。图中的 100 Hz 仅用于频轴显示换算。
见[原始测量](results/compartmental_brainwaves.json)和[复现步骤](docs/mainline.md#activity-comparison)。

## 模型与数值语义

```text
j_t       = W @ s_t                          # PELS 为 W @ s_emit
d_(t+1)   = rho_d*d_t + (1-rho_d)*tanh(j_t + dendritic_drive_t)
u_t       = (1-c)*j_t + c*d_(t+1) - k*a_t
s_(t+1)   = clip(alpha*s_t + (1-alpha)*gain*tanh(u_t + drive_t), 0, 1)
a_(t+1)   = rho_a*a_t + (1-rho_a)*s_(t+1)
rho       = exp(-dt/tau)
```

三状态每 tick 都更新，只有胞体通过突触传播。PELS 无发射时**保持**持久电流，
不是因为单个神经元低于阈值就自动切换矩阵。矩阵复杂度 `O(BM+BN)`，内存
`O(M+BN)`；原生事件传播访问发射源出边，仍扫描 `B*N` 个源。
`dt/tau` 使用同一任意单位，示例值不是实验校准值。

文献、更新顺序与限制：[近期研究与神经元模型](docs/neuron-research-2026.md)。

## 已验证的主线性能：v0.2.0

相同树突模型、拓扑、参数与输入，RTX 5070 Laptop，FP32。单位 ms/tick：

| N | 实际 M | B | 参考矩阵 → 原生矩阵 | 加速 | 参考 PELS → 原生 PELS | 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 65,416 | 1 | 0.284 → 0.012 | 23.84× | 0.355 → 0.021 | 17.27× |
| 50,000 | 999,787 | 1 | 0.327 → 0.063 | 5.19× | 0.423 → 0.041 | 10.20× |
| 50,000 | 999,787 | 8 | 0.671 → 0.397 | 1.69× | 0.747 → 0.184 | 4.06× |
| 166,000 | 9,998,214 | 1 | 0.769 → 0.489 | 1.57× | 0.848 → 0.347 | 2.44× |
| 166,000 | 24,988,704 | 1 | 1.444 → 1.094 | 1.32× | 1.541 → 0.964 | 1.60× |

- 第一组 profiler：矩阵 **29→1**、PELS **36→2** kernel/tick；瞬时额外分配约减少 **57% / 17%**。
- 矩阵最大绝对误差 `4.47e-7–5.96e-7`；非零阈值原生 PELS 对同阈值参考为 `5.27e-4–5.59e-4`，对精确矩阵约 `0.00386–0.00438`。均为观测值，不是一般保证。
- PELS 分母是矩阵增量传播的同模型参考，不是旧点神经元 native event。没有外推训练速度、其他 GPU 或生物拟合质量。

[性能报告](docs/performance-0.2.0.md) · [原始样本与源码 SHA256](results/compartmental_performance.json)。
旧点神经元的 cuSPARSE、训练和 50M 边数据留在[历史报告](docs/performance.md)，
不能当作新三状态模型的测量。

## 验证与复现

```powershell
python -m unittest discover -s tests -q
python scripts/check_links.py
$env:NEUROSIM_TEST_NATIVE="1"
scripts\native_env.bat python -m unittest discover -s tests -p test_native_compartmental.py -v
scripts\native_env.bat python benchmarks/compartmental.py --large --profile --output runs/mainline/performance.json
```

v0.2.0 发布记录：**204 项 CUDA/native 测试通过**，memcheck / synccheck 各 10 项且
0 errors，PR/main 的 Linux/Windows × Python 3.10/3.12 与文档 CI 通过；wheel
编译 smoke、源码包和 6 个公开附件下载校验通过。当前 checkout 另有统一入口回归测试；
以实际 discovery 数量为准，不将新增测试冒充旧发布结果。见[验证记录](docs/verification.md)。

## 主线、扩展与历史实验的边界

| 范围 | 状态与入口 |
|---|---|
| **主线基础仿真** | 三状态神经元 + 稀疏拓扑 + 矩阵/PELS + reference/native + checkpoint；[主线指南](docs/mainline.md) |
| 多巴胺与可塑性 | 区域化学、D1/D2、资格迹、权重更新、调度/重放在已有点神经元运行时实现；尚未和树突原生 GPU 主线统一，见 [API](docs/api.md) |
| 延迟与结构发育 | 通信、迁移、候选连边/修剪有独立模块和测试；不自动包含在主线 CLI，见 [架构](docs/architecture.md) |
| MNIST、倒立摆、五子棋 | 独立任务探针；历史精度/控制结果不是新模型的任务验证，见 [实验](docs/experiments.md) 与 [结果](results/REPORT.md) |
| NeuroBody | 离线运动学控制已接公共树突＋慢适应方程；前端未接入、未胜过 PD，见 [源码与复盘](demo/README.md) |
| NeuroLM / MiniMind | 独立 MIT 递归语言模型，三状态皮层 + 海马；[代码与权重](llm/neurolm/README.md) |
| NeuroSim Label Core | 独立情绪标签神经核，仅推理；[GitHub 权重与证据边界](emotion/label_core/README.md) |
| Cortex-LM | 历史独立语言模型研究，不作为基础仿真默认入口；未自动迁移到树突模型，见 [子项目](llm/README.md) 与 [报告](llm/REPORT.md) |

“完整”限于上述已接通的基础神经仿真闭环，不是所有实验模块都已融合。后续主线重点：
联合化学/可塑性与树突核、活动率扫描与设备端选路、训练优化、125M 边端到端和任务对照。
CUDA 源码已随 v0.2.0 wheel 打包，不再列为未完成项。

## 导航与贡献

- [上手](docs/getting-started.md) · [主线配置与选路](docs/mainline.md) · [全部文档](docs/index.md)
- [研究与方程](docs/neuron-research-2026.md) · [原生构建](docs/native-build.md) · [范围](docs/scope.md)
- `src/neurosim_gpu/` 核心包；`csrc/` 原生核；`benchmarks/` 测量；`experiments/` 任务；`llm/` 独立语言模型；`emotion/` 情绪标签模型；`tests/` 回归。
- [贡献指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md) · [引用](CITATION.cff) · [安全报告](SECURITY.md)

除 [NeuroLM 独立 MIT 子项目](llm/neurolm/LICENSE)等明确例外外，项目权利人有权许可的原创软件采用 [CC BY-NC 4.0](LICENSE)（知识共享署名—非商业性使用 4.0 国际），具体条件以原文为准；分享时须履行署名等义务并标明修改。超出许可允许范围的商业使用须另行取得书面授权，见 [商业授权](COMMERCIAL.md)。授权范围及历史权利见 [LICENSING.md](LICENSING.md)，第三方例外见 [第三方声明](THIRD_PARTY_NOTICES.md)。这是公开源码的非商业许可项目。

本仓库与 [grasp-lyrl/neurosim](https://github.com/grasp-lyrl/neurosim)
和 [neurosim/neurosim](https://github.com/neurosim/neurosim) 无关，不与其做性能排名。
