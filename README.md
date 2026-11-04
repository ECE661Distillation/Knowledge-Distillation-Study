# ECE 661 — Knowledge Distillation Study

研究：MNIST 经典 KD、CIFAR-10 reverse KD、CIFAR-100 KD/DKD 与可选的减少学生数据实验。

## 当前阶段：面向 final presentation 的完整交付

**先读 [两周目标、分工与验收清单](docs/final_plan.md)。** 按 2026-11-03 起两周暂以 11/17 倒排，实际课程日期待核实。统一计划说明当前证据、DZH/NK/YYP 的任务 ID、交付物、依赖、截止点、正式实验与最终评估缺口，以及给 GPT 的接手请求。

本阶段从“流程接通与初步检查”推进到“正式比较 → 最终测试 → 可复现结果 → 完整演示”。MNIST 当前仅有历史 pilot；CIFAR 正式配置仍待共同确认。任务分配不代表参数已定稿，也不把尚未实现的正式 MNIST/最终测试/减少数据入口视为已有功能。

## 快速开始

团队环境：Apple Silicon、macOS 14+、Python 3.11.15。Intel Mac 或 Linux/CUDA 的兼容配置须另行验证，见[环境说明](docs/environment.md)。

```sh
git clone https://github.com/ECE661Distillation/Knowledge-Distillation-Study.git
cd Knowledge-Distillation-Study
conda env create -f environment.yml
conda activate ece661-kd
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```

已建环境只需 activate。Smoke 使用合成 CPU 数据，不下载数据集。VS Code/Cursor 选择 ece661-kd 解释器。

## 协作

| 成员 | 长期分支 | 主要范围 |
| --- | --- | --- |
| Ke Ning（NK） | ke-dev | CIFAR-10 完整比较、CIFAR-100 分量消融、对应图表与讲述 |
| Zhonghan Dai（DZH） | zhonghan-dev | CIFAR-100 教师/学生基线、KD/DKD、教师共享、共享最终评估与集成 |
| Yanpei Yu（YYP） | yanpei-dev | MNIST 正式模式/温度/缺类实验、结果汇总与演示稿整合；减少数据为可选扩展 |

从最新 main 开发；相关修改集中在个人分支，以阶段性 PR 交付，至少一名队友 review。使用 merge commit，保留长期分支。命令与冲突处理见[Git 教程](docs/git_workflow.md)；共享模块边界和 AI 修改规则见 [CONTRIBUTING.md](CONTRIBUTING.md) / [AGENTS.md](AGENTS.md)。

## 代码与文档入口

- `src/`：共享模型、数据、损失、训练/评估及检查点工具；实验不复制训练循环。
- `configs/`：开发配置可执行；`*_reference.yaml` 是待填写/确认的研究模板，`baseline_candidate.yaml` 是待确认的具体提案，不会自动启动正式训练。
- `scripts/`、`tests/`：运行入口、环境检查、CPU 测试；`experiments/` 按实验组织工作。
- [MNIST](experiments/mnist/README.md)：模型、初步结果与运行入口。
- [CIFAR-10 reverse KD](experiments/reverse_kd/README.md)：ResNet-20/56、数据加载、共享 CE/KD 入口与运行方法。
- [CIFAR-100 协作与运行](docs/cifar100.md)：NK/DZH 只需从这里查看配置、目标定义、教师交接。
- [架构与接口](docs/architecture.md) · [实验协议](docs/experiment_protocol.md) · [环境维护](docs/environment.md)。

CIFAR-100 流水线支持 CE/KD/DKD 与分量消融。正式训练参数须由团队共同确认；baseline 配置为 provisional 时，入口拒绝启动。MNIST 已有初步运行，CIFAR-10 已有开发入口；两者完整研究比较、减少数据和最终测试集评估仍待完成。

`data/`、`checkpoints/`、`outputs/` 是被忽略的本地文件；`results/` 仅存实验汇总及必要来源说明，临时验证记录放 `outputs/`。不要提交数据集、权重、密钥或原始运行日志。CUDA 需目标机预检，当前 runner 不支持 TPU；付费资源和实际权重外部上传均需确认。
