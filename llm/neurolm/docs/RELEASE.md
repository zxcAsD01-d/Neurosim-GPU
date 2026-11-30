# 发布整理与验证记录

日期：2026-11-30（北京时间）。

## 目录与兼容

将 NeuroLM / MiniMind 隔离在 `llm/neurolm/`，作为独立 MIT Python 包；旧 Qwen3 Cortex-LM 入口保留。
`llm/README.md` 改为路线导航，原介绍迁至同级 `README.cortex.md`，保持其图片与文档相对链接。
主仓库新增目录地图和许可例外说明，不移动引擎源码、旧实验或历史提交。

## 必要的发布改动

- 提取原模型类与依赖的 NMDA Triton 核，不引入 kev 或原服务器 sys.path。
- 训练脚本改成包内导入和环境变量路径；原训练目录没有改写。
- 加入 Safetensors 导出/严格加载、固定版本 SHA256 下载和真正逐 token 的会话入口。
- v1/v2 公开脚本修正重复学习率缩放；v1 仍为已知采样缺陷的历史对照，不推荐新训练。
- 删除夸大的模块介绍和一般精度保证，明确几何坐标尚不控制前向拓扑。
- 发布汇总报告，不发布原始聊天、数据缓存和生成样例；输入 JSON 错误显式报错。

首次发布的 13 份权重在导出时逐键逐张量核对，严格加载覆盖所有变体。
其他本次检查结果见 [机器可读发布验证](../reports/release_validation.json)。

原始脚本和原 .pt 的哈希只表示来源；整理后的文件内容已改变，应以 Git 提交与发布 manifest 校验。
旧 .pt 未保存优化器/RNG；Safetensors 转换不增加这些信息，也不恢复训练中的动态记忆。

## Memory v3.1 权重更新

新增独立实验变体 `memory-v3.1-best`，取 checksum 协议开发集所选的第 1,200 步；默认项仍为 `chat-hq`，历史变体不覆盖。
Safetensors 保留 228 个张量的数值与 dtype，包括 BF16 皮层权重和 FP32 海马参数，模型文件约 168.5 MiB。
转换器支持旧发布快照、训练检查点和纯 state dict；加载器读取 `hippocampus_dtype`，CUDA CLI 使用 BF16 autocast。

远端 20 项测试全部通过；导出模型重测 256 至 32K 的问答消融和语言 PPL，与研究检查点一致。
固定 Hugging Face 提交下载后再校验 SHA256，并严格加载核对原张量数值。
公开权重不含优化器、RNG、会话记忆或原始聊天，不能代替服务器上的可恢复训练检查点。

[机器可读发布验证](../reports/memory_v31_release_validation.json) · [研究结果与限制](MEMORY_V3.md)
