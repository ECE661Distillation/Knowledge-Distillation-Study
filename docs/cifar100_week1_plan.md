# CIFAR-100 本周交付与 DZH/Ke 交接

周期：2026-10-27 至 2026-11-02。这里只管理 DZH 与 Ke 共享的 CIFAR-100 工作；不改动 YYP 的 MNIST 或 Ke 的 reverse-KD 实验。

## 当前交付状态

| 项目 | 证据/交付物 | 状态 |
| --- | --- | --- |
| 统一环境、共享入口与损失检查 | [环境补验](../results/team_environment_recheck_20261026.json)、72 项测试、真实小批量 CE/KD/DKD | 已验证 |
| 共享代码审阅 | [PR #4](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/4) | DZH 转述 NK 认可当前实现；GitHub 尚无正式 review/合并 |
| 正式训练协议 | [候选配置](../configs/cifar100/baseline_candidate.yaml) 与下表 | 首组 CE 已确认，标记 agreed；见确认记录 |
| 统一环境完整轮次测速 | [有界配置](../configs/cifar100/baseline_runtime_check.yaml)、[实测摘要](../results/week1_runtime_20261027.json)，每种角色仅一轮 | 已运行并复核权重 |
| 正式教师 CE / 学生 CE 基线 | [启动快照](../results/week1_baselines_launch_20261027.json)，两个完整、可追溯的运行及验证曲线 | 按用户要求暂不继续；教师保留 46 轮断点，学生未启动 |
| 合格教师交接 | [交接规范](checkpoint_handoff.md)，完整教师来源与接收端校验 | 等正式教师完成及存储位置确认 |

运行与环境的历史证据见 [compute_preflight_status.md](compute_preflight_status.md)。不要把开发检查视为正式基线，也不要将旧版本/不同配置的日志拼接成一条曲线。

## 10/27 本地单轮实测

ece661-kd / Python 3.11.15 / PyTorch 2.14.1 / Apple M2 MPS，接电、串行运行。两种角色均覆盖 45,000 张训练图片与完整 5,000 张验证图片。源提交 6178cf8，启动时工作目录干净；训练实现指纹与此前验证一致。

| 角色 | 训练秒数 | 训练/验证/保存合计秒数 | 进程峰值 RSS（MiB） | 单轮验证准确率 |
| --- | ---: | ---: | ---: | ---: |
| 教师 ResNet-32x4 | 221.95 | 229.89 | 662.81 | 9.08% |
| 学生 ResNet-8x4 | 61.26 | 63.15 | 682.53 | 12.66% |

两个 best.pt 重新加载后，完整验证准确率/CE 与日志一致；last.pt 含完整训练状态，模型参数与本轮 best.pt 一致。教师虽然完成这一轮开发配置，正式入口仍拒绝把它当作研究教师。这些单轮准确率是诊断数据，不能判断最终教师质量或比较方法效果。RSS 不是 GPU 峰值或整机内存。

仅将实测总轮次时间乘以 240：教师约 15.33 小时、学生约 4.21 小时，首组 CE 合计约 19.54 小时。此估算包含每轮验证/保存，不含启动时间，也没有测量持续温升影响；只覆盖一个种子的一组 CE 基线，不包含 KD/DKD 或多种子，不是云端费用报价。此次确认后采用同一台本地 MPS 串行运行；远程设备与付费安排不在本次授权内。

## 首组 CE 已确认的协议与后续未决项

2026-10-27，Zhonghan 在本任务中明确回复“已确认上述配置和实现”，转述 NK 已认可首组 CE 协议和 PR #4 当前实现。确认范围、配置校验值及尚未授权事项记录在[确认记录](../results/week1_protocol_confirmation_20261027.json)。这是用户转述的线下确认，不冒充 GitHub review；PR 仍未合并。原 baseline_reference.yaml 保留未决字段，后续 KD/DKD/消融系数与三个种子集合仍未定稿。

| 项目 | 候选值 | 当前状态 |
| --- | --- | --- |
| 环境 | ece661-kd，Python 3.11.15，仓库精确依赖版本 | 本机补验通过；Ke 仍需验证其机器 |
| 模型 | 教师 ResNet-32x4，学生 ResNet-8x4；logits 为 [batch, 100] | NK 认可由 DZH 转述；GitHub review 仍待记录 |
| 数据划分 | 官方训练集分层 90%/10%，45,000 训练 / 5,000 验证；split seed 42 | 首组 CE 已确认 |
| 划分校验值 | f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78 | 已确认为首组 CE 的共享划分 |
| 首组基线训练 seed | 42 | 首跑 42 已确认；后续三个种子仍待确定 |
| 数据访问 | 教师和学生都只用训练部分；验证无随机增强；官方测试集保留最终评估 | 必须共同遵守 |
| 批大小 / 轮数 | 64 / 240；每轮完整训练与验证 | 首组 CE 已确认 |
| 优化器 | SGD：lr 0.05，momentum 0.9，weight decay 0.0005 | 首组 CE 已确认 |
| 日程 | 第 150/180/210 轮后 lr 乘 0.1 | 首组 CE 已确认；后续学生比较保持匹配 |
| 本周基线目标 | CE 权重 1.0 | 首组 CE 已确认 |
| KD（后续阶段） | 0.1 CE + 0.9 KD，T=4，无 warmup | 显式参考系数，待确认 |
| DKD（后续阶段） | CE + min(epoch/20, 1) × (TCKD + 8 NCKD)，T=4 | 显式参考系数，待确认 |
| 算力 | 本地 MPS 串行教师→学生 | 当前执行方式；未申请远程资源 |
| 教师分享位置 | 团队认可的私有 Drive 或等效存储 | 待确定；未上传权重 |

确认记录已收到并保留原话。只将首组 CE 配置提升为 agreed；不将 pilot/development 权重升级为正式结果，不改动模型/训练实现/划分/学习率等已确认值。输出归档目录明确设为 outputs/week1-baselines-s42，便于与旧开发运行区分。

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

正式配置已经确认并提交，DZH 使用 baseline_candidate.yaml 完成两个 CE 运行。每轮保存验证准确率/CE、训练/总耗时及 best.pt/last.pt；按同一角色、同一配置与实现指纹恢复。完整教师须核查验证曲线、完整验证集指标和来源；训练完成标记本身不代表质量合格。

PR review 通过、获准合并后，各自在自己的长期开发分支提交现有工作，再执行 git fetch origin、git merge origin/main、环境/测试验证、git push。不要重置其他人的分支，不要因需要共同起点删除开发成果。

本周完成标准：共享协议与代码经过交叉审阅；完整教师/学生基线有可检查的记录；Ke 能校验并加载同一教师。大模型 API、远程 GPU/TPU 分配和实际教师文件的外部上传均须另行确认。

## 本次改动范围

- configs/cifar100/baseline_candidate.yaml：首跑参数经确认后从 provisional 提升为 agreed；原参考模板不改。
- configs/cifar100/baseline_runtime_check.yaml：教师/学生共享的单轮 development 配置。
- docs/cifar100_week1_plan.md：当前状态、待确认协议、角色边界、实测与完成标准。
- docs/checkpoint_handoff.md：教师包、来源记录与接收端核验；未生成虚构的正式权重链接。
- results/week1_runtime_20261027.json：两次真实运行和重载核验的小型摘要。
- results/week1_protocol_confirmation_20261027.json：DZH 转述 NK 确认的原话、范围与配置校验值。
- results/week1_baselines_launch_20261027.json：正式任务启动、首轮与恢复状态的快照，不是完成报告。
- README.md、experiments/dkd/README.md：新增本周工作入口。
- docs/cifar100_week1_status.md：标明旧记录为历史快照并指向当前状态，原记录保留。

本次没有修改共享训练实现、队友实验脚本或依赖版本。已检查两份新配置、未确认配置的拒绝启动行为、文档链接和 Git 忽略规则。此前 72 项测试对应的训练实现指纹保持不变；本次新增验证是上面的两个真实完整单轮运行和重载检查，并未将旧测试冒充为新执行。

## 正式本地运行管理

**2026-10-28 最新范围：只把 NK 当前需要的共享配置、代码与说明交付 PR #4，不执行后续训练。** 已确认没有本任务训练进程，学生队列已关闭；教师 46 轮断点和旧日志保留。旧状态文件曾停留在 running，现已标记 stopped_by_user。此前的训练授权不用于自动恢复；后续运行需要用户新指令。以下为历史启动依据与原运行机制，不表示任务仍在运行。

启动时使用干净提交 ecc9a10、已确认配置和统一环境；首个正式教师轮次已覆盖完整 45,000/5,000 划分，恢复状态含优化器、日程、loader 与 MPS RNG。启动前 72 项测试再次通过（4.31 秒）；后台编排的串行、失败停止、重复运行保护及实际恢复曲线合并检查通过。实时进度以本机状态/日志为准，启动 JSON 是历史快照，不能代替最终结果。

控制与状态文件位于被忽略的 outputs/week1-baselines-s42/_control/；status.json 记录当前阶段，worker.log 保留逐轮输出。完整训练由本地后台任务串行执行 teacher→student，每个角色 240 轮。开始后可在各运行目录的 metrics.jsonl 查看完成轮次、验证指标、LR 与耗时；last.pt 保存轮次边界状态。请先确认任务是否在运行，避免手动启动第二份同配置作业。

运行使用 ece661-kd，并只在任务期间阻止闲置自动睡眠。保持接电、开盖；合盖、手动休眠、退出系统或断电仍可能中断。中断后保留全部目录，按同一配置/角色从 last.pt 恢复；不要把旧开发检查接到正式曲线里。

后台任务会核对配置/实现指纹与工作目录，在教师完成并复核后才启动学生。若训练代码/配置发生变化、训练失败或验证不通过，它会停止并在状态文件记录原因，不自动重试、不删除结果。训练期间请避免修改这些共享实现与配置；文档或 PR 状态更新须保持可追溯。

完成训练后，后台任务会将完整验证复核、配置/来源、指标与曲线数据写入本地交付目录，供最终审阅及 PR 更新。不会合并 main、上传权重、分配远程算力或自动改变后续实验配置。正式教师质量和最终共享位置仍需审阅。
