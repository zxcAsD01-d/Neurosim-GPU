# 第三方来源与许可

以下条目明确根软件许可的例外，不替代上游完整条款或全部分发义务。

- PyTorch（BSD-style license）由用户单独安装；其他依赖同样保留各自许可与署名，见 pyproject.toml 和相应上游包。
- Qwen、MiniMind 相关数据、基座权重和实验输入的来源及条款见 [llm/DATA.md](llm/DATA.md)，根软件许可不覆盖其独立权利。
- 外部论文、图表和第三方实验资料不因被引用而获得本项目的重新授权。
- 历史主项目 Apache-2.0 授权及 NOTICE 保持有效，见 [原许可](licenses/legacy/Apache-2.0.txt)、[原 NOTICE](licenses/legacy/NOTICE.txt) 和 [版本边界](LICENSING.md)。

- 新增 NeuroLM / MiniMind 原创代码与本次权重独立采用 MIT，范围见 [llm/neurolm/LICENSE](llm/neurolm/LICENSE)。其 tokenizer 在 MiniMind 文本上训练；来源和隐私边界见 [数据说明](llm/neurolm/docs/DATA.md)。不包含 Qwen3 模型参数，也不依赖未发布的 kev 模块。
