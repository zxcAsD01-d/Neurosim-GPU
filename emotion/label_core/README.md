# NeuroSim Label Core：情绪神经核推理包

**已结档、保留维护的标签状态模型。代码、固定连接图和三份权重直接随 GitHub 仓库发布，离线推理无需另行下载模型。**

本目录仅包含推理、合成输入示例、回归测试及汇总报告。需要 Python ≥3.10、PyTorch ≥2.7、Safetensors；
实际调用仓库的 `DendriticDynamics / DendriticMatrixRuntime`，默认使用 CPU FP32 参考路径。
许可沿用主引擎的 [CC BY-NC 4.0](LICENSE)，不属于 NeuroLM 的独立 MIT 范围。

## 模型做什么

输入为上游系统提供的 **96D 标签分布 + 23D 事件特征**；输出下一条 SELF 发言的动机、情绪、行为分布和发言概率，
同时提供内部状态探针。这里的 SELF 指被建模的发言者，标签顺序固定为动机 16D、情绪 16D、行为 64D。
模型没有文本编码器或文字回复生成器；输入原始中文前，需要上游标签器。
本包不依赖未公开的 KEV 模块，但上游标签的语义顺序必须匹配原协议。
[标签与事件类型表](src/neurosim_label_core/assets/taxonomy.json) 保留原顺序，API 的 `label_names()` 与 CLI 输出也提供名称。

~~~mermaid
flowchart LR
  L[外部 96D 标签与事件信息] --> F[119D 特征]
  F --> I[输入电极：胞体与树突刺激]
  I --> R[内部稀疏回环：s / d / a]
  R --> O[输出电极]
  O --> H[情绪 / 动机 / 行为 / 发言概率]
  O --> R
  R --> P[内部状态探针]
  T[事件间隔 dt] --> R
~~~

默认模型将 1024 个神经元划分为输入 256、内部 512、输出 256。
每个事件执行 3 个传播 tick，仅第一个 tick 注入输入；从输出区 `[s_out, d_out]` 读出。
事件间隔按每个神经元学得的半衰期同时衰减胞体、树突和适应状态。tick 是模型计算步，不对应生物毫秒。

## 安装与首次推理

从仓库根目录执行；先安装适合硬件的 PyTorch，然后安装当前仓库源码及本包：

~~~bash
python -m pip install -e . -e emotion/label_core
python -m neurosim_label_core --input emotion/label_core/examples/synthetic_events.json
~~~

默认 `scale-1024`；可加 `--variant v2-512` 或 `--variant v1-512`。
`--output result.json` 保存结果；`--device cuda` 使用 CUDA FP32 参考矩阵推理，不编译原生扩展。
不要把主引擎其他后端、精度或 ROCm 的验证自动视为本包已验证。
示例为人工构造的数值标签，不是现实对话或情绪质量演示。

## 权重与版本

| 版本 | 神经元 / 突触 | 参数量 | 事件 tick / 输出读出 | 文件大小 |
|---|---|---:|---|---:|
| **scale-1024（默认）** | 1024 / 24,070 | 200,362 | 3 / 胞体 + 树突 | 596,068 B |
| v2-512 | 512 / 9,457 | 97,685 | 3 / 胞体 + 树突 | 273,778 B |
| v1-512（历史） | 512 / 7,158 | 82,714 | 2 / 仅胞体 | 225,444 B |

权重位于 [assets](src/neurosim_label_core/assets/manifest.json) 同目录，共约 1.04 MiB。
三份 Safetensors 各含 32 个 FP16 参数张量及 2 个整数拓扑张量；运行时将参数展开为 FP32，严格加载且冻结。
加载器校验 SHA256。图的边按原始 CSR 权重顺序固化，运行时无需随机重建，也不依赖 NumPy 或原训练脚本。
清单记录原检查点和原模型定义的 SHA256，便于追溯；本目录不发布训练程序、原始数据、优化器或会话记忆。

## 增量调用

~~~python
import torch
from neurosim_label_core import EventEncoder, LabelEvent, load_model, probabilities

model = load_model("scale-1024", device="cpu")
encoder = EventEncoder()
session = model.new_session(batch_size=1)
event = LabelEvent(
    probs96=[1 / 16] * 32 + [1 / 64] * 64,
    is_self=False, dt_seconds=0, flags=0, media_type=0,
)
x, dt = encoder.encode(event)
result = probabilities(session.step(x.unsqueeze(0), dt.unsqueeze(0)))
print(result["emo_probs"], result["speak_probability"])
# 后续只 encode / step 新事件；新会话同时 encoder.reset() 和 session.reset()。
~~~

`model(features, dt_seconds)` 接受 FP32 `[B,T,119]` 与 `[B,T]` 张量，每次从 `s=0.1,d=0,a=0` 开始。
`session.run(...)` 接受同样形状，`session.step(...)` 接受 `[B,119]` 与 `[B]`，二者均保留三状态。
CUDA 使用时将输入张量移到模型相同设备。每段输入的首个 dt 仍是相对上一事件的真实间隔，不能每段强制归零。
每个独立会话单独创建编码器与 session；一个 batch 的会话应按相同槽位持续输入。
更换模型设备或参数后应重新创建 session。运行中的 session 只存在内存中，不随权重发布。

原训练只验证 48 事件窗口；增量接口的数学续接一致性不代表跨无限事件的情绪或长期记忆质量已获验证。

## 119D 输入协议

| 索引（从 0 开始） | 内容 |
|---|---|
| `0:16` / `16:32` / `32:96` | 动机 / 情绪 / 行为概率；三段各自和为 1，不做跨头归一化 |
| `96` / `97` | 当前事件属于 SELF / 非 SELF |
| `98` | `log1p(dt_seconds) / 14` |
| `99` / `100` | `flags & 16` 的 @ 标志 / `flags & 32` 的回复标志 |
| `101` | 非 SELF、带上述任一标志且 SELF 近期度 >0.3 的启发式标记，不是真实收件人地址 |
| `102` | 距离最近有效 SELF 发言的 `exp(-间隔秒数/300)`；无历史为 0，当前 SELF 为 1 |
| `103:109` | flags 的低 6 位，逐位转为 0/1 |
| `109:119` | `min(media_type,9)` 的 10 类 one-hot，类别顺序见 taxonomy.json 的 media_map |

JSON 格式参照 [合成示例](examples/synthetic_events.json)。`dt_seconds` 的编码器范围为 0–1,209,600 秒；
`flags` 为无符号 16 位整数，`media_type` 为非负整数，`is_self` 必须为 JSON 布尔值。
`flag_bits` 中记录的是位序而非掩码，例如 `has_at=4` 对应掩码 `1<<4=16`。
事件类型为 none/image/market_face/face/video/audio/file/forward/json/other，依次对应 0–9。
`flags & (4|8)` 非零时，原协议将该事件的 119D 特征全部置零，但仍衰减状态并执行传播 tick，
不更新最近 SELF 时间。零特征不等于零刺激，因为输入投影含 bias。
直接传张量时，调用方负责保持此特征协议；模型层仅检查形状、FP32、设备、有限值及非负 dt。

输出键为 `mot_logits / emo_logits / beh_logits / speak_logit` 及
`probe_mot_logits / probe_emo_logits / probe_pol_logits`；`probabilities(...)` 分别执行 softmax 或 sigmoid。
极性探针的顺序为正向、中性、负向。发言概率未经阈值校准，包内不会自动触发对外发言。

## 结果、边界与核验

默认模型历史留群测试：三头平均 Top-1 **58.03%**、平均 Top-3 **83.56%**，发言 AUROC **0.7563**。
这些是对上游教师标签的预测结果，不能等同于人类情绪识别、自然语言理解、真实情感或文字问答能力。
原报告基于训练结束的 FP32 模型；本次发布源于其 FP16 快照，历史指标不冒充导出后重新测量。
各版本、切分边界与本次推理验证见 [结果说明](docs/RESULTS.md) 和 [发布验证记录](reports/release_validation.json)。

~~~bash
python -m unittest discover -s emotion/label_core/tests -v
python scripts/check_links.py
~~~

[情绪路线导航](../README.md) · [全仓库地图](../../PROJECTS.md) · [主 README](../../README.md)
