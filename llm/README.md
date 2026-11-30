# 语言模型路线导航

本目录按路线划分入口。新 NeuroLM 与旧 Cortex-LM 的架构、权重、结果和许可分别管理。

情绪标签预测项目 [NeuroSim Label Core](../emotion/label_core/README.md) 位于独立 emotion/ 目录，
仅发布推理代码和 GitHub 权重；它没有文本生成头，不属于本表的语言模型路线。

| 路线 | 定位 | 代码和入口 | 许可 |
|---|---|---|---|
| **NeuroLM / MiniMind** | 当前发布的三状态皮层 + 海马递归语言模型 | [中文 README](neurolm/README.md)、[独立包](neurolm/src/neurolm/)、[权重](https://huggingface.co/zxcAsD01/NeuroLM) | [MIT](neurolm/LICENSE) |
| Cortex-LM / Qwen3 3+2 | 保留 Qwen3 前后层、替换中间层的历史研究 | [原始概览](README.cortex.md)、[完整报告](REPORT.md) | [原仓库许可](../LICENSING.md) |

## 目录约定

~~~text
llm/
  README.md           路线总入口
  neurolm/            NeuroLM 独立包、内核、训练、下载、评测和文档
  README.cortex.md    旧 Cortex-LM 介绍
  src/                旧 Cortex-LM 源码，原路径保留
  configs/            旧 Cortex-LM 配置
  scripts/            旧 Cortex-LM 脚本
  docs/               旧 Cortex-LM 技术记录
  results/            旧 Cortex-LM 结果
  DATA.md / REPORT.md 旧 Cortex-LM 数据说明与报告
~~~

新路线的文件放入独立子目录，不再继续向旧 scripts/results 混放。
不要将旧 Cortex-LM 的 1024 神经元、Qwen3 基座或 PPL 表套用到新 NeuroLM。

[返回全仓库导航](../PROJECTS.md)。
