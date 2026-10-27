# CIFAR-100 本周交付与 DZH/Ke 交接

周期：2026-10-27 至 2026-11-02。这里只管理 DZH 与 Ke 共享的 CIFAR-100 工作；不改动 YYP 的 MNIST 或 Ke 的 reverse-KD 实验。

## 当前交付状态

| 项目 | 证据/交付物 | 状态 |
| --- | --- | --- |
| 统一环境、共享入口与损失检查 | [环境补验](../results/team_environment_recheck_20261026.json)、72 项测试、真实小批量 CE/KD/DKD | 已验证 |
| 共享代码审阅 | [PR #4](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/4) | 等待队友 review；未合并 |
| 正式训练协议 | [候选配置](../configs/cifar100/baseline_candidate.yaml) 与下表 | 待共同确认；仍为 provisional |
| 统一环境完整轮次测速 | [有界配置](../configs/cifar100/baseline_runtime_check.yaml)、[实测摘要](../results/week1_runtime_20261027.json)，每种角色仅一轮 | 已运行并复核权重 |
| 正式教师 CE / 学生 CE 基线 | 两个完整、可追溯的运行及验证曲线 | 尚未开始 |
| 合格教师交接 | [交接规范](checkpoint_handoff.md)，完整教师来源与接收端校验 | 等正式教师完成及存储位置确认 |

运行与环境的历史证据见 [compute_preflight_status.md](compute_preflight_status.md)。不要把开发检查视为正式基线，也不要将旧版本/不同配置的日志拼接成一条曲线。

## 10/27 本地单轮实测

ece661-kd / Python 3.11.15 / PyTorch 2.14.1 / Apple M2 MPS，接电、串行运行。两种角色均覆盖 45,000 张训练图片与完整 5,000 张验证图片。源提交 6178cf8，启动时工作目录干净；训练实现指纹与此前验证一致。

| 角色 | 训练秒数 | 训练/验证/保存合计秒数 | 进程峰值 RSS（MiB） | 单轮验证准确率 |
| --- | ---: | ---: | ---: | ---: |
| 教师 ResNet-32x4 | 221.95 | 229.89 | 662.81 | 9.08% |
| 学生 ResNet-8x4 | 61.26 | 63.15 | 682.53 | 12.66% |

两个 best.pt 重新加载后，完整验证准确率/CE 与日志一致；last.pt 含完整训练状态，模型参数与本轮 best.pt 一致。教师虽然完成这一轮开发配置，正式入口仍拒绝把它当作研究教师。这些单轮准确率是诊断数据，不能判断最终教师质量或比较方法效果。RSS 不是 GPU 峰值或整机内存。

仅将实测总轮次时间乘以 240：教师约 15.33 小时、学生约 4.21 小时，首组 CE 合计约 19.54 小时。此估算包含每轮验证/保存，不含启动时间，也没有测量持续温升影响；只覆盖一个种子的一组 CE 基线，不包含 KD/DKD 或多种子，不是云端费用报价。正式设备与训练安排仍待确认。

## 需要 DZH 与 Ke 确认的候选协议

这些是明确的提案，不代表已经获得 Ke 同意。原 baseline_reference.yaml 中的未决字段保留不变。确认后记录确认人、日期与 PR/会议依据，再将候选配置改为 agreed、提交干净代码，并启动正式运行。

| 项目 | 候选值 | 当前状态 |
| --- | --- | --- |
| 环境 | ece661-kd，Python 3.11.15，仓库精确依赖版本 | 本机补验通过；Ke 仍需验证其机器 |
| 模型 | 教师 ResNet-32x4，学生 ResNet-8x4；logits 为 [batch, 100] | 等待共享实现 review |
| 数据划分 | 官方训练集分层 90%/10%，45,000 训练 / 5,000 验证；split seed 42 | 提案 |
| 划分校验值 | f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78 | 已在开发检查中生成；不等于正式采纳 |
| 首组基线训练 seed | 42 | 提案；后续中心比较的三个种子仍待确定 |
| 数据访问 | 教师和学生都只用训练部分；验证无随机增强；官方测试集保留最终评估 | 必须共同遵守 |
| 批大小 / 轮数 | 64 / 240；每轮完整训练与验证 | MDistiller 参考提案 |
| 优化器 | SGD：lr 0.05，momentum 0.9，weight decay 0.0005 | 参考提案 |
| 日程 | 第 150/180/210 轮后 lr 乘 0.1 | 参考提案；所有学生方法一致 |
| 本周基线目标 | CE 权重 1.0 | 提案 |
| KD（后续阶段） | 0.1 CE + 0.9 KD，T=4，无 warmup | 显式参考系数，待确认 |
| DKD（后续阶段） | CE + min(epoch/20, 1) × (TCKD + 8 NCKD)，T=4 | 显式参考系数，待确认 |
| 算力 | 先完成本地 MPS 测速，再选择正式训练位置 | 未申请远程资源；付费前确认预算 |
| 教师分享位置 | 团队认可的私有 Drive 或等效存储 | 待确定；未上传权重 |

确认记录：**尚未收到**。候选配置保持 provisional，现有 runner 会拒绝误启动它。

## 给 Ke 的审阅入口

请在 PR #4 上指出具体文件/问题；实现已提供，不需要重新写另一份模型、数据或训练循环。

1. src/models/resnet.py：结构、参数量、logits-only 接口；tests/test_cifar100.py 检查前后向与参考尺寸。
2. src/data/cifar100.py：固定分层划分、增强、验证隔离、manifest 校验；教师不能使用看过这份验证集的外部预训练权重。
3. src/losses/kd.py、dkd.py、objective.py：KL(teacher || student)、T²、按样本平均、显式 CE/权重/warmup；tests/test_distillation.py 包含独立概率定义与梯度参照。
4. src/train.py、teacher.py、checkpoint.py：共享回调、教师 eval/no-grad/冻结、来源与完整验证检查、断点恢复。

确认共享实现与配置后，DZH 跑完整教师/学生 CE 并提供同一份合格教师。Ke 的 TCKD/NCKD 消融使用同一模型、数据、teacher manifest、种子和训练预算；只切换 loss 配置。完整消融不属于本次单轮测速的验收内容。

## 本地运行与共同版本

```sh
conda activate ece661-kd
python -m scripts.check_environment
python -m pytest -q
python -m scripts.smoke
# 下面两个运行均为 development，每个完整一轮；串行运行。
python -m scripts.run_cifar100 --config configs/cifar100/baseline_runtime_check.yaml --role teacher
python -m scripts.run_cifar100 --config configs/cifar100/baseline_runtime_check.yaml --role student
```

正式配置确认并提交后，DZH 才使用 baseline_candidate.yaml 完成两个 CE 运行。每轮保存验证准确率/CE、训练/总耗时及 best.pt/last.pt；按同一角色、同一配置与实现指纹恢复。完整教师须核查验证曲线、完整验证集指标和来源；训练完成标记本身不代表质量合格。

PR review 通过、获准合并后，各自在自己的长期开发分支提交现有工作，再执行 git fetch origin、git merge origin/main、环境/测试验证、git push。不要重置其他人的分支，不要因需要共同起点删除开发成果。

本周完成标准：共享协议与代码经过交叉审阅；完整教师/学生基线有可检查的记录；Ke 能校验并加载同一教师。大模型 API、远程 GPU/TPU 分配和实际教师文件的外部上传均须另行确认。

## 本次改动范围

- configs/cifar100/baseline_candidate.yaml：填好首跑候选参数，保留 provisional 与启动保护；原参考模板不改。
- configs/cifar100/baseline_runtime_check.yaml：教师/学生共享的单轮 development 配置。
- docs/cifar100_week1_plan.md：当前状态、待确认协议、角色边界、实测与完成标准。
- docs/checkpoint_handoff.md：教师包、来源记录与接收端核验；未生成虚构的正式权重链接。
- results/week1_runtime_20261027.json：两次真实运行和重载核验的小型摘要。
- README.md、experiments/dkd/README.md：新增本周工作入口。
- docs/cifar100_week1_status.md：标明旧记录为历史快照并指向当前状态，原记录保留。

本次没有修改共享训练实现、队友实验脚本或依赖版本。已检查两份新配置、未确认配置的拒绝启动行为、文档链接和 Git 忽略规则。此前 72 项测试对应的训练实现指纹保持不变；本次新增验证是上面的两个真实完整单轮运行和重载检查，并未将旧测试冒充为新执行。
