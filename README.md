# NeuroSim GPU

[![CI](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/ci.yml/badge.svg)](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/ci.yml) [![NeuroLM CI](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/neurolm.yml/badge.svg)](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/neurolm.yml)

**中文** | [English](README.en.md)

面向计算神经科学与 GPU 稀疏计算的研究仓库，包含三状态神经仿真引擎、递归语言模型 NeuroLM，以及独立的 Label Core 推理项目。各路线有独立代码入口、使用文档与许可说明。

## 项目路线

| 路线 | 内容 | 入口 |
|---|---|---|
| NeuroSim-GPU 引擎 | 胞体、树突、慢适应三状态；稀疏矩阵与 PELS 传播；参考与 CUDA/ROCm 原生后端 | [快速开始](docs/getting-started.md) · [主线指南](docs/mainline.md) · [`src/neurosim_gpu/`](src/neurosim_gpu) |
| NeuroLM / MiniMind | 固定状态递归语言模型、训练与增量推理、公开权重 | [项目文档](llm/neurolm/README.md) · [Hugging Face](https://huggingface.co/zxcAsD01/NeuroLM) |
| NeuroSim Label Core | 基于 NeuroSim 三状态内核的标签状态推理模型与随仓库发布的权重 | [使用文档](emotion/label_core/README.md) · [结果记录](emotion/label_core/docs/RESULTS.md) |
| 其他研究路线 | Cortex-LM、NeuroBody、任务实验与历史基线 | [项目地图](PROJECTS.md) |

## 快速开始：仿真引擎

需要 Python 3.10+ 和 PyTorch 2.7+。CPU 运行无需本地编译工具链：

```bash
python -m pip install -e .
python -m neurosim_gpu.simulate --steps 100 --output runs/quickstart/cpu.json
```

CUDA 原生矩阵后端（Windows）：

```powershell
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --steps 1000 --output runs/quickstart/cuda-matrix.json
```

首次原生调用会编译扩展。Linux、ROCm、精度选项、checkpoint 与 Python API 见[构建指南](docs/native-build.md)、[主线指南](docs/mainline.md)和[API 文档](docs/api.md)。

## 局部可塑性研究 · v0.4.0

同一条突触更新规则在什么条件下减少背景漂移？我们在 32 套连线上比较了加性更新和软边界更新。关闭活动缩放时，软边界使未提示正权突触的合并漂移增加；启用缩放后，漂移减少主要来自 D2 样受体组。将两种规则置于同一条缩放序列下，差值再次转正。

- [论文、脚本与数据](paper/local_plasticity_v040/README.md) · [实验设计和复现指南](docs/releases/v0.4.0.md)
- [v0.4.0 发行包](https://github.com/zxcAsD01-d/Neurosim-GPU/releases/tag/v0.4.0) · [v0.3.0 参考观测](https://github.com/zxcAsD01-d/Neurosim-GPU/releases/tag/v0.3.0)

在仓库根目录运行以下命令，先核对文件清单，再从已保存的数组重算统计。推荐 Python 3.12。

```bash
python paper/local_plasticity_v040/audit.py --hashes-only
python -m pip install numpy==2.2.6 scipy==1.16.3
python paper/local_plasticity_v040/audit.py --replay
```

## 文档与实验

- [文档总览](docs/index.md)：安装、API、架构、模型范围、性能、验证与结果记录。
- [实验规范](docs/experiment-standard.md)：命名、seed、配置快照、环境信息、统计与归档格式。
- [代码维护规范](docs/code-maintenance.md)：模块边界、API、测试、文档与变更流程。
- [任务级实验入口](docs/experiments.md)：MNIST 与倒立摆实验及结果分析。
- [性能结果](docs/performance-0.2.0.md)与[验证记录](docs/verification.md)：测量环境、命令、输出与检查范围。

查看实验配置：

```bash
python experiments/run_suite.py --list
```

## 开发验证

```bash
python -m unittest discover -s tests -q
python scripts/check_links.py
```

原生 GPU 回归、wheel/sdist 构建和分路线测试见[代码维护规范](docs/code-maintenance.md)及各子项目文档。

## 许可与引用

核心引擎与独立研究路线的许可范围见 [LICENSE](LICENSE)、[LICENSING.md](LICENSING.md)、[PROJECTS.md](PROJECTS.md)和[第三方声明](THIRD_PARTY_NOTICES.md)。NeuroLM 采用独立 MIT 许可，详见 [`llm/neurolm/LICENSE`](llm/neurolm/LICENSE)。引用信息见 [CITATION.cff](CITATION.cff)。
