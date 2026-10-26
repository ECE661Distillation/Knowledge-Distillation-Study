# 本地训练与算力预检记录 — 2026-10-26

结论：本轮本地检查和后续统一环境补验均通过，PR #4 等待团队审阅。尚不代表正式基线完成，也不代表 CUDA/TPU 已验证。没有调用大模型 API，没有申请远程 GPU/TPU。

## 团队 Python 3.11 环境补验

根据团队要求，单独按 environment.yml 创建 ece661-kd，保留原 .venv 和全部旧训练结果。Python 3.11.15、pip 26.0.1、全部 requirements.txt 版本及 17 个原生 Conda 包均与仓库配置/lock 一致。没有为通过检查而调整依赖规格或训练逻辑。

| 检查 | 结果 |
| --- | --- |
| scripts.check_environment | 全部版本一致；MPS 可用、CUDA 不可用 |
| pip check | 无依赖冲突 |
| pytest | 72 项通过，12.31 秒，CPU |
| scripts.smoke | CPU 合成训练、评估、检查点往返通过 |
| 真实 CIFAR-100 / MPS | 教师 CE、学生 CE、KD、DKD 各 3 个训练批次与 3 个验证批次通过（各 12 张图片） |
| 学生权重重载 | 小批量验证指标与保存前一致 |

本次真实数据检查使用已有数据和明确标记的 pilot 教师，不支持蒸馏效果或教师质量结论。未重新运行下面的三轮趋势实验；该历史记录仍属于 Python 3.12.14。补验使用干净提交 f95de7a，训练代码指纹仍为下文的同一值。详细版本、运行 ID、SHA 和指标见[补验摘要](../results/team_environment_recheck_20261026.json)。

环境复验已完成；共享模型、数据划分与损失定义的队友 review 仍待完成。PR #4 尚未合并。

## 实际运行结果

Apple M2 / 8 GiB / macOS 15.2，Python 3.12.14、PyTorch 2.14.1、torchvision 0.29.1，使用本地 MPS。学生为 ResNet-8x4（1,233,540 参数）。使用 provisional 配置：训练/划分种子 42、按类别分层划分 45,000 张训练与 5,000 张验证、batch 64、CE、SGD lr 0.05 / momentum 0.9 / weight decay 0.0005。未使用官方测试集。

这三轮来自本次新运行：第 1 轮结束后正常退出，再从 last.pt 恢复第 2、3 轮，配置未变。没有把之前单轮 pilot 的日志拼接进来。

| 轮次 | 训练 CE | 验证准确率 | 验证 CE | 训练/验证/保存合计秒数 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3.8390 | 12.66% | 3.8272 | 57.85 |
| 2（恢复） | 3.2372 | 21.60% | 3.3135 | 62.82 |
| 3 | 2.7726 | 24.34% | 3.1656 | 58.91 |

损失下降、准确率上升，符合短程学习检查的预期。重新加载第 3 轮最佳模型，在完整 5,000 张验证集上得到同样的 24.34% 和 3.165571389 CE。不能由三轮结果推断最终精度、蒸馏增益或长时间云端成本。

训练运行使用干净提交 e773c65，源代码指纹为 `0105143309a854656a5857306eae3b9f553bd51ebeedcf5776473aaaec45b102`，划分指纹为 `f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78`。随后合入团队 main 的环境/协作更新，训练代码指纹保持不变。运行时原分支名 feat/cifar100-week1 已按团队规范改为长期分支 zhonghan-dev；保留原日志中的真实来源信息。

## 验证范围

- 同步最新 main 后，CPU 上 **72 项 pytest 全部通过**（3.43 秒）；合成 smoke 的训练/评估/检查点往返通过；现有本地环境的 pip check 无依赖冲突。
- 使用真实 CIFAR-100 的 16 张图片、随机裁剪和翻转，在确定性 CPU 上比较连续训练与断点恢复：下一轮 loss、全部参数和 BatchNorm 缓冲区完全相同。
- 实际 MPS 上完成上述三轮恢复训练和最佳模型复核。没有声称 MPS 恢复与不中断运行逐位一致。
- 实际 MPS 上分别完成 KD/DKD 的 12 张训练图片、12 张验证图片接线检查；损失有限、权重组合符合配置，DKD 首轮 warmup 为 1/20。另用每种方法 8 张真实图片核对教师参数及 BatchNorm 缓冲区未改变，教师没有梯度。
- 接线检查明确使用短程 pilot 教师并打开非研究 override；不能用其 0% 的小样本验证准确率评判 KD/DKD 效果。正式 baseline 会拒绝这种教师。
- 覆盖 NaN/Inf 损失或梯度在更新前停止、无学生梯度、原子检查点写入失败保留旧文件、配置/代码指纹不符拒绝续训、教师校验值/划分不符拒绝使用、warmup 恢复等情况。
- 本机显式 CUDA 请求及 TPU 请求均在数据加载前被拒绝。没有实际 CUDA/TPU 运行证据。

完整指标、运行 ID、配置、检查点 SHA 和限制记录在 [小型结果摘要](../results/compute_preflight_20261026.json)。原始日志与权重保留在本地被忽略的 outputs/ 中，不进入 Git 历史；没有删除旧结果。

## 环境与协议说明

保留队友合入的 environment.yml、requirements.txt、AGENTS.md 和长期分支规范。最初三轮检查使用已有 Python 3.12.14 环境：相对团队 pins，networkx 为 3.7（团队 3.6.1）、numpy 为 2.5.4（团队 2.4.6）、未安装 wheel。这些差异保留在原始结果中。后续 Python 3.11.15 团队环境已完成上文补验并精确匹配版本；最终算力环境仍需单独验证，不能用 pip check 代替版本一致性检查。

这轮没有更改既有划分、训练种子或教师/学生数据权限。验证新增单独的 generator，避免消耗训练增强 RNG；这是明确的 RNG 隔离改动。原 evaluate 返回值保留 accuracy/examples，新增 cross_entropy。train_epoch 保留原监督调用，新增可选 teacher 参数；共享训练/评估/工具修改用于实现蒸馏、异常值拦截和可靠保存，需 Ke 审阅后合入。

KD/DKD 的参考系数和 warmup 都是 provisional；研究模板保留需共同确定的空字段。配置含义与固定的 MDistiller 参考见[预检方法](compute_preflight.md)。不同目标的总损失不能直接比较大小。

## 本阶段修改文件

以下为相对最新 main 的阶段性修改，包含此前尚未交付的第一周工作；没有修改 MNIST、reverse KD 或 reduced_data 的实验脚本。

| 文件 | 作用 |
| --- | --- |
| README.md | 保留团队 Conda/固定分支教程，更新已实现功能和验证入口 |
| configs/cifar100/baseline_pilot.yaml、baseline_reference.yaml | 有界 CE 检查和待确认的正式 CE 配置 |
| configs/cifar100/student_local_check.yaml、student_development.yaml | 既有单轮检查与本次三轮恢复检查 |
| configs/cifar100/kd_reference.yaml、dkd_reference.yaml、cuda_smoke.yaml | 显式蒸馏系数/教师路径模板与目标 CUDA 有界检查 |
| src/models/resnet.py、src/models/__init__.py | CIFAR x4 ResNet 及模型导出 |
| src/data/cifar100.py、src/data/__init__.py | CIFAR-100 加载、固定分层划分及数据接口 |
| src/losses/kd.py、dkd.py、objective.py、__init__.py | KD/DKD 数学项、显式组合/warmup、诊断项及导出 |
| src/train.py、src/evaluate.py | 共享蒸馏调用、异常值拦截及验证 CE |
| src/utils.py、src/checkpoint.py | 明确设备选择、原子保存、校验值与完整训练状态恢复 |
| src/teacher.py、src/provenance.py | 教师来源/数据权限检查与训练实现指纹 |
| src/profiling.py、scripts/profile_cifar100.py | 参数/FLOPs 约定与有界硬件测速 |
| scripts/run_cifar100.py | CE/KD/DKD/分量入口、运行记录、暂停恢复及教师清单导出 |
| tests/test_cifar100.py、test_distillation.py | 数据/模型/入口/恢复集成测试与数学参照测试 |
| tests/test_objective.py、test_teacher.py、test_training_guards.py | 系数/warmup、教师来源和失败停止测试 |
| third_party/mdistiller.LICENSE | 参考实现的许可与署名 |
| experiments/dkd/README.md | 本实验的执行入口及后续任务 |
| docs/architecture.md、experiment_protocol.md | 实际接口和可复现性约定 |
| docs/cifar100_week1.md、cifar100_week1_status.md | 第一周范围、来源与早期验证记录 |
| docs/dzh_local_training.md | Cursor 打开已有仓库的方法；同步新分支名及环境说明 |
| docs/compute_preflight.md、compute_preflight_status.md | 检查方法、付费前条件和本轮实际证据 |
| docs/environment.md | 保留统一环境规范并追加本轮复验记录 |
| results/cifar100_week1_checks.json、compute_preflight_20261026.json、team_environment_recheck_20261026.json | 小型历史证据、三轮检查和统一环境补验摘要 |

## 下一步

先请队友 review 本阶段 PR，尤其共享 ResNet/训练接口、划分与目标定义。审阅并获准合并后，三人分别将 origin/main 合入自己的开发分支，在各自机器验证统一环境，形成共同实验起点。确认正式配置与种子集合后，再训练和验证合格的完整 CE 教师/学生，随后做匹配预算的 KD/DKD 与分量比较。

若选择付费算力，先确定单张 CUDA GPU、实际价格、预算上限、持久化输出和停机方式，再由用户确认。获准后先在目标机器执行小批量 smoke、检查点重载/恢复和所选蒸馏方法预检，再安排完整训练。当前入口为单设备，不含混合精度/分布式实现；TPU 仍未支持。正式多种子比较、官方测试集评估和减少学生数据实验均未开始。
