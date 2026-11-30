# 架构与增量状态

## 计算路径

`model.py` 提取原脚本中的四个模型类及 CA3 chunkwise 算法，保留 state_dict 键和核心数学方程。
输入经过 embedding，依次经过皮层带、海马单元，再通过共享 embedding 权重产生词表 logits。
不存在 Transformer self-attention 层；q/k/v 的命名用于海马矩阵读写，不是历史 KV cache。
带内 `lat_in / SiLU / lat_out` 是门控线性混合，不应因“纯神经元”项目名称而隐去。

## 皮层三状态

每 token、每皮层单元更新胞体 s、树突 d、慢适应 a：

~~~text
g     = sigmoid(ug + w_gd * d_prev)
zd    = tanh(ud + w_ds * s_prev)
d     = lam_d * d_prev + (1 - lam_d) * g * zd
s     = lam_s * s_prev + (1 - lam_s) * SiLU(us + coupling*d - beta*a_prev)
a     = lam_a * a_prev + (1 - lam_a) * sigmoid(s)
~~~

参数是可学习的门控/衰减系数，不是已标定的离子通道常数。
序列训练由 Triton 内核扫描，单 token 推理由 PyTorch 方程更新；浮点路径应实测对齐，不宣称一般误差小于某个常数。

## 海马启发记忆

EC：RMSNorm 后形成读写编码与写入门控。q/k 各有 kernel=4 的 depthwise 因果卷积。
DG：ReLU 阈值和归一化编码；加 `1e-4` 后并非严格零稀疏。
CA3：每单元保存 `[batch, 8, 64, 64]` 的 FP32 记忆矩阵：

~~~text
M_dec = lambda * M_prev
error = value - M_dec @ key
M     = M_dec + eta * outer(error, key)
read  = M @ query
~~~

CA1：归一化、门控后投影回共享总线。输出投影可零初始化，用于新增单元时暂不改变残差输出。
这是一种可微快权重记忆，不等于真实海马解剖仿真。

## 固定状态和增量输入

`streaming.init_state` 初始化皮层三状态、海马矩阵及 q/k 环形缓冲，`streaming.step` 每次只接收当前 token。
状态占用对已经消费的历史长度为 O(1)，但对模型规模和 batch 并非常数。
每单元 CA3 矩阵约 128 KiB/batch，另有卷积缓冲；不含模型参数和中间计算。
`chat` 的交互模式不会把前几轮原文重新拼接送入模型，`/reset` 才显式清空全部状态。

训练 `forward_hidden` 每次从零状态计算一个完整样本，CA3 使用 chunkwise 算法。
历史训练入口未续接跨样本状态，不能把这些权重的增量推理能力等同于跨样本持续训练已完成。

新增研究入口 `stateful.forward_chunk` 支持皮层三状态、CA3 矩阵和因果卷积缓冲的跨块续接与梯度；
`train_memory_v3` 在同一长样本内部连续分块训练，独立故事之间仍重置。
它保留原模型连接和参数布局；`forward_hidden` 的零初态行为没有改变，见 [Memory v3](MEMORY_V3.md)。

## 拓扑与几何的边界

`pos_3d` 和 `pos_3d_init` 是随权重保存的 buffer。
`migrate_3d` 由输入/输出权重范数推导 z 轴位移；位置未进入 forward 的连接计算，因此目前属于几何元数据更新。
模型仍由顺序皮层带和海马单元组成，没有集成主仓库稀疏仿真引擎里的任意断裂重连或神经元迁移机制。
内部时序回环来自递归状态更新，不能据此推断“自发思考”或意识。

返回 [README](../README.md)。
