# 代码维护规范

本文件规定仓库内代码变更的边界与检查要求。具体数值语义以实现和对应设计文档为准；实验数据与性能主张按[实验规范](experiment-standard.md)归档。

## 模块边界

| 路径 | 责任 |
|---|---|
| `src/neurosim_gpu/` | 仿真引擎、公共 API、状态与执行后端 |
| `csrc/` | CUDA/HIP 原生扩展 |
| `benchmarks/` | 性能与机制测量程序 |
| `experiments/` | MNIST、CartPole 等任务级实验 |
| `tests/` | 引擎单元与回归测试 |
| `llm/neurolm/` | 独立递归语言模型及其训练、推理和发布验证 |
| `emotion/label_core/` | 独立 Label Core 推理包 |
| `demo/` | NeuroBody 等离线演示与适配器 |
| `docs/` | 契约、协议、结果和验证记录 |

跨目录共享行为时先确定状态所有权和调用边界，再提取公共实现。不要让兼容入口静默改变方程、参数默认值或 checkpoint 语义。项目整体状态见[架构文档](architecture.md)，数值契约见[设计文档](design.md)。

## Python 与原生代码约定

- 支持 Python 3.10 及以上；公共函数和类提供类型注解，复杂状态与数值约定写入 docstring。
- 遵循文件内既有命名和格式；四空格缩进，约 88 列作为软目标。仓库当前不强制自动格式化器。
- 参数校验在入口处完成；错误信息说明无效值、允许范围或恢复操作。对外 API 改动同步更新示例和文档。
- 核心运行时只增加有明确理由的依赖；可选项目的依赖留在其子项目清单内。
- CUDA/HIP 快路径避免逐 tick 的设备到主机同步、隐式张量复制和未记录的 CPU 回退。检查器、同步诊断和统计收集应由调用方显式启用。
- 原生核保持输入布局、dtype、边界行为和参考实现一致；近似路径声明阈值与误差测量方法。
- 不以 microbenchmark 结果代替端到端任务结果，也不把一个模型路线的性能数字移植到另一路线。

## 测试与变更

1. 新行为在 `tests/` 添加最小回归用例，覆盖正常路径、边界输入和主要错误路径。
2. CPU 正确性测试保持可运行；GPU 专属测试在设备或编译器不可用时显式跳过，并说明原因。
3. 运行时、checkpoint、配置或公共 API 变化时，检查旧格式和已有调用方式的兼容性。
4. 性能优化用相同拓扑、输入、batch、dtype、设备和精度基线比较，并记录测量命令。
5. 更新受影响文档的唯一权威位置；新测量按实验规范归档，已发布版本的数据不原位覆盖。
6. 提交前运行单元测试、文档链接检查及受影响子项目测试；发布构建另行运行发行包检查。

## 常用检查

```powershell
python -m unittest discover -s tests -q
python scripts/check_links.py
python -m build
python scripts/check_distribution.py
```

原生 CUDA 测试需按[原生构建指南](native-build.md)准备 PyTorch 与工具链。完整提交要求见仓库根目录的 [`CONTRIBUTING.md`](../CONTRIBUTING.md)。

---

[← 文档总览](index.md)
