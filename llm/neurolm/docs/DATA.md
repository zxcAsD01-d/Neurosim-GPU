# 数据来源、隐私与再分发

本路线使用 MiniMind 相关预训练/SFT 文本以及本地群聊/回复对齐数据。
分词器在 MiniMind pretrain_hq 文本前 120,000 条中筛取长度不少于 20 的文本，训练 ByteLevel BPE，词表 16,384；实际分词器随代码与权重发布。
没有将 Qwen3/MiniMind 的 Transformer 参数并入本路线；MiniMind 在这里主要表示语料与项目沿革。

上游入口：[MiniMind](https://github.com/jingyaogong/minimind)、[MiniMind 数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset)。
历史下载的具体版本与完整授权链未在原训练目录中完整固化；使用者应自行核对所取数据版本、来源许可及使用权。
本项目不替第三方数据重新授权，不宣称训练数据已经完成完整 PII/版权审计。

## 本次公开内容

- 原创模型、内核、训练/评测脚本、16K 分词器、模型参数和不含逐条文本的汇总指标。
- Safetensors 仅含 state_dict 张量，不附带原 .pt 的 generations、训练样例、路径或聊天报告。
- 合成记忆测试中的人名/暗号是构造的测试实体，不能据此推断真实人物。

## 不公开内容

- 原始 QQ/群聊/回复数据，预训练与 SFT 的本地 JSONL、压缩包。
- token 数组、训练样本 .pt、私有响应掩码、原始生成日志、凭据或服务器配置。
- 旧报告中的私人对话和可识别样例。

`train_full_human_scale` 的人名列表是脚本生成的说话人别名，不是原群成员身份映射。
相关旧文件名含 human/QQ，不能据文件名认定来源已经全部审计。
模型参数仍可能记忆训练文本；未完成模型级隐私泄漏审计，公开权重不代表消除了这种风险。

代码及此次权重使用 [MIT](../LICENSE)；原始训练语料、第三方依赖及其权利不随之改变。
