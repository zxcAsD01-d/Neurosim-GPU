# 仓库项目地图

| 目录 | 职责 | 入口 |
|---|---|---|
| **src/neurosim_gpu/**、**csrc/** | NeuroSim-GPU 主仿真引擎，参考实现与 CUDA/ROCm 原生核 | [主 README](README.md)、[主线文档](docs/mainline.md) |
| **llm/neurolm/** | NeuroLM / MiniMind：三状态皮层与海马递归语言模型，独立 MIT 包 | [中文 README](llm/neurolm/README.md)、[Hugging Face](https://huggingface.co/zxcAsD01/NeuroLM) |
| **emotion/label_core/** | NeuroSim Label Core：已结档、保留维护的情绪标签神经核，仅推理与三份 GitHub 权重 | [中文 README](emotion/label_core/README.md)、[结果](emotion/label_core/docs/RESULTS.md) |
| llm/ 的 src/configs/scripts/results | 旧 Qwen3 Cortex-LM 研究，保留原路径与证据 | [旧路线概览](llm/README.cortex.md)、[路线索引](llm/README.md) |
| demo/ | NeuroBody 身体/感觉/动作实验 | [NeuroBody](demo/README.md) |
| benchmarks/、results/ | 引擎测量程序、历史结果与数值证据 | [性能文档](docs/performance.md) |
| experiments/ | 引擎任务实验，非 NeuroLM 训练入口 | [实验说明](docs/experiments.md) |
| tests/ | 主引擎与旧 Cortex-LM 回归 | [验证指南](docs/validation.md) |
| docs/ | 主引擎设计、验证和范围 | [文档导航](docs/index.md) |
| paper/ | 论文源码与图表 | [论文说明](paper/README.md) |
| scripts/ | 全仓库构建、链接检查与工具链助手 | [贡献说明](CONTRIBUTING.md) |

## 放置规则

1. 语言模型按路线建独立目录，代码、依赖、配置和报告跟随路线，入口收录到 llm/README.md。
2. 新 NeuroLM 包单独安装；根目录安装 neurosim-gpu 不会顺带安装或切换语言模型。
3. NeuroLM 大权重托管到 Hugging Face，GitHub 保存固定版本下载清单；Label Core 的小型 Safetensors 与固定拓扑直接入库。所有权重提供 SHA256；原始数据、机器缓存和运行日志不发布。
4. 历史引擎和旧 Cortex-LM 文件保留兼容路径；整理目录不改写旧结果或替换已有模型。
5. 各子项目许可按明确范围处理：[许可范围](LICENSING.md)。NeuroLM 的 MIT 不改变其余项目原许可。
6. 情绪／标签状态模型放在 emotion/ 下，由 [情绪路线导航](emotion/README.md) 归属；Label Core 不是语言模型，也不混入 llm/ 的训练入口。
