# CIFAR-100 协作与运行

> Current artifact status: all five seed-42 student conditions are complete. Use the [result inventory](../results/README.md) and [root README](../README.md) for the final comparison and portable configs. Dated development/approval notes below describe historical stages; they are not outstanding tasks.

DZH 负责教师/学生 CE 基线、KD、完整 DKD与教师共享；NK 负责 TCKD/NCKD 消融。复用同一套模型、划分、教师和训练循环，仅通过配置选择目标。

## 配置与接口入口

| 路径 | 用途与状态 |
| --- | --- |
| [baseline_reference.yaml](../configs/cifar100/baseline_reference.yaml) | 缺省参数的 CE 模板；补齐并确认后才可用于正式运行 |
| [baseline_candidate.yaml](../configs/cifar100/baseline_candidate.yaml) | CE 候选配置，status: provisional；须与所有正式训练参数一起由团队确认 |
| [baseline_agreed_s42.yaml](../configs/cifar100/baseline_agreed_s42.yaml) | 2026-11-06 用户确认已与 NK 共同同意，授权本机依次启动 seed-42 Teacher CE / Student CE 各 240 轮；数值与候选相同，仅状态及输出目录不同 |
| [student_ce_agreed_s42_tpu.yaml](../configs/cifar100/student_ce_agreed_s42_tpu.yaml) | 第四周独立 Student CE 复跑，seed 42，单芯片 TPU，240 轮 |
| [kd_table1_candidate.yaml](../configs/cifar100/kd_table1_candidate.yaml) | 与 NK PR #9 相同的 Table 1 KD 候选；CE/KD=1/1、20 轮预热 |
| [dkd_reference.yaml](../configs/cifar100/dkd_reference.yaml) | 已补齐与 CE 候选相同的首个 seed、划分、设备和日程；完整 DKD，仍为 provisional，教师路径待交接 |
| [kd_table1_agreed_s42_tpu.yaml](../configs/cifar100/kd_table1_agreed_s42_tpu.yaml)、[full_dkd_agreed_s42_tpu.yaml](../configs/cifar100/full_dkd_agreed_s42_tpu.yaml) | 已确认的 seed-42 TPU 正式配置，使用同一教师和固定划分 |
| [kd_reference.yaml](../configs/cifar100/kd_reference.yaml) | 单独保留的 0.1 CE + 0.9 KD、无预热模板；不是 Table 1 对照 |
| [baseline_pilot.yaml](../configs/cifar100/baseline_pilot.yaml)、[baseline_runtime_check.yaml](../configs/cifar100/baseline_runtime_check.yaml)、[student_development.yaml](../configs/cifar100/student_development.yaml) | 小批量/完整单轮/三轮开发检查，均不是正式基线 |
| [模型](../src/models/resnet.py)、[数据](../src/data/cifar100.py)、[损失组合](../src/losses/objective.py) | ResNet-32x4/8x4、固定划分及 CE/KD/DKD/分量目标 |
| [运行入口](../scripts/run_cifar100.py)、[架构说明](architecture.md) | 配置校验、共享循环、教师与恢复接口 |

参数以 YAML 为准。候选配置使用官方训练集分层 45,000/5,000 划分，训练/划分种子均为 42；正式划分、种子、日程及损失系数须由团队共同定稿。验证无随机增强，官方测试集不用于选参。

共享 split SHA-256：`f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78`。教师只看训练部分；在全部 50,000 张图片上训练的外部教师已见过本项目验证集，不能直接替换。

## 第二周：DZH 与 NK 的对接

按 [NK 的第二周计划及配置提案（PR #9）](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/9)
准备。2026-11-07，DZH 完成了配置对齐、教师验收入口、集成检查及首个 seed 的教师/学生 CE 完整训练，最佳模型通过完整验证集复算。以下待审查项记录的是 11 月 7 日的状态。[首轮验收与蒸馏结果](#首轮正式蒸馏-seed-42)。
本分支已从 main 集成 NK 的 PR #9 与 YYP 的 PR #11。Table 1 KD 文件沿用 NK 的原文件，CIFAR-10 与 TCKD/NCKD 候选、路线图及消融定义保持主分支版本。

共同协议提案：ResNet-32x4 → ResNet-8x4；固定分层 45k/5k、split seed 42；
SGD、batch 64、240 epochs、lr 0.05、momentum 0.9、weight decay 5e-4；
每轮结束更新 scheduler，150/180/210 轮结束后 lr ×0.1。
训练增强为 RandomCrop(32,padding=4) → RandomHorizontalFlip → ToTensor → Normalize，
mean=(0.5071,0.4867,0.4408)、std=(0.2675,0.2565,0.2761)；验证只做 ToTensor/Normalize。
使用单设备 float32、num_workers=0，无混合精度。以完整 5k 验证 accuracy 选 best，
相同 accuracy 保留更早轮次；CE 为辅助报告，不另作 tie-breaker。官方测试集留到协议冻结后的最终评估，现阶段不读取。

令 w(e)=min(e/20,1)，e 从 1 开始，蒸馏项均包含一次 T² 和 batch mean：

| 条件 | 总目标 | 配置/负责人 |
| --- | --- | --- |
| Teacher CE / Student CE | CE | baseline_candidate.yaml / DZH |
| Table 1 KD | CE + w(e) × KD | kd_table1_candidate.yaml / DZH，沿用 NK 提案 |
| TCKD-only | CE + w(e) × TCKD | tckd_candidate.yaml / NK，已集成 PR #9 |
| NCKD-only | CE + w(e) × NCKD | nckd_candidate.yaml / NK，已集成 PR #9 |
| Full DKD | CE + w(e) × (TCKD + 8 × NCKD) | dkd_reference.yaml / DZH |

[论文 §3.2、附录 A.2/A.4](https://arxiv.org/pdf/2203.08679)支持 Table 1 单位权重及
20 轮线性预热的这一解释；这是本项目拟采用的解释，待 NK 共同复核。
单位 NCKD 与 β=8 Full DKD 同时改变分量和系数，不能解释为仅增加 TCKD 的效果。
我们的 45k 训练集、验证选 best 和 MPS 均不同于作者协议，不能宣称精确复现论文精度。

首轮候选 seed 为 42；重复实验建议学生 seeds=[42,43,44]，所有方法共用 split seed 42。
建议先固定一名 seed-42 完整 CE 教师，在各学生 seed 下复用同一 checkpoint/manifest/hash；
这衡量固定教师下的学生训练变异，不包含重新训练教师的变异。每个 seed 下 CE/KD/DKD
及对应分量条件配对学生初始化、增强和 shuffle 顺序；不得用上一个方法的学生权重初始化下一个方法。
首个 seed 及不同 seed 的配置/输出目录应独立保存，不能原地改配置后恢复旧断点。
报告每个 seed 的 accuracy、配对差值以及三次结果的 mean±sample SD（ddof=1）。

正式启动前共同确认：上述协议与预热解释、seed/教师映射、训练设备与预算、
教师最低完整验证 accuracy（由团队选定，不把论文测试精度当验收阈值）、选模规则。
随后仅将已确认的配置改为 agreed 并提交，确保训练来源干净可追溯。
本轮补齐 YAML 和 schema 验证不代表共同批准，开发检查不能作为正式训练的前几轮续接。

2026-11-06 后续授权：用户确认已与 NK 共同同意并要求启动本机训练。
因此单独保存 baseline_agreed_s42.yaml（agreed），保留原候选及所有历史快照；
授权执行 Teacher CE → 独立 Student CE，均 seed 42、240 轮，数值协议不变，
共用上述固定划分，不恢复开发断点。按本机单轮外推合计约 37.5 小时，
本次队列使用 48 小时总时限，失败时停止后续任务，保留每轮断点。
队列等待首次接电后才开始训练和计时；运行中若改用电池且电量降至 10% 则停止，保留已有断点，需人工检查后恢复。
训练在独立、干净的本地代码副本中执行，避免日常开发改变正在运行的来源。
教师最低验证 accuracy 尚未给出；用户于 2026-11-07 明确确认尚未约定，要求列入 PR 供 NK 审查。后续接收验收前必须明确；本次授权不自动启动
KD/DKD/分量条件或额外学生 seeds，也不上传教师权重。

执行顺序：先集成并通过全部测试；本机 GPU 上顺序测量 teacher CE、student CE，
避免两个任务争抢 8GB 统一内存。确认正式预算后先训练独立 teacher CE 和 student CE；
教师完成 240 轮并通过验收后，DZH 接 KD/Full DKD，NK 接 TCKD/NCKD。
共享参数、训练实现或依赖变更后重新检查兼容性；不绕过恢复身份校验。

### 第二周交付与待审查项（2026-11-07）

NK 路线图中 Nov 3–9 的目标是集成、共同定稿、启动长训练与准备后续实验；
五组 CIFAR-100 学生条件的首轮完整结果安排在 Nov 10–16，三种核心条件的重复安排在 Nov 17–23。
本次提交交付已完成的工程与首 seed CE 阶段，供团队审查；教师验收条件尚未全部定稿，不能将整个团队第二周清单标为全完成。

| DZH 本周事项 | 当前证据与状态 |
| --- | --- |
| 共同 CIFAR-100 协议 | CE 数值设置已获共同确认；KD/DKD 候选已对齐。教师最低验证 accuracy 未约定，须 NK/DZH 在审查中明确，不能事后写成训练前已确定 |
| 硬件与耗时 | MPS 实际训练完成；完整已完成轮次耗时合计教师约 15.78h、学生约 5.32h，不含等待、停机及未完成的批次，不是未来运行保证 |
| 启动完整 Teacher CE / 独立 Student CE | 两者均完成 240 轮，保存逐轮曲线、恢复状态与最佳模型；完整 5k 验证复算通过 |
| 准备 Classical KD / Full DKD | 本地候选已绑定实际教师及原始 manifest，并核对来源/文件 SHA；仍为 provisional、allow_unvalidated_teacher=false，正式启动保护仍生效，未运行正式蒸馏 |
| 教师共享与验证流程 | 发送/接收流程及验证工具完成；本地交接包逐文件校验通过。私有存储位置、实际上传/接收及 NK 验收尚未完成 |
| 审查与合并 | PR #10 交付上述阶段；已按 NK 意见集成 main 中的 PR #9/#11，待 NK 再次审查；本分支不自行将 PR #10 合入 main |

NK/DZH 审查时明确记录教师质量门槛（0–1）、是否接受本教师及其选模规则；
该门槛属于训练完成后的共同审查，不能用来声称训练前预注册。
随后确认私有共享位置与上传授权，接收端使用下述真实校验值及共同门槛运行验收。
实际验收及配置批准完成后再启动 KD/Full DKD，NK 的分量条件复用同一教师。

### 已完成 CE 基线：seed 42

两项训练来源均为干净提交 `b63d07c19b2632958dc4f73fd0b7d085e5663198`，
配置为 [baseline_agreed_s42.yaml](../configs/cifar100/baseline_agreed_s42.yaml)，
训练实现 SHA-256 为 `352a32e6a14893cd9678b50c2495dd3cfa530c510fafea080299c506cb046ad9`。
本地冻结副本保留该提交及依赖，后续 TPU 适配未改变这两项训练的来源。

| 模型 | 完成轮数 | 最佳轮次 | 最佳验证 accuracy | 最佳验证 CE | 第 240 轮 accuracy | 参数量 | 推理 FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher ResNet-32x4 | 240 | 209 | 78.52% | 0.93252040 | 78.10% | 7,433,860 | 2,166,081,536 |
| Student ResNet-8x4 CE | 240 | 189 | 71.50% | 1.11316544 | 70.40% | 1,233,540 | 354,142,208 |

[小型结果汇总 CSV](../results/cifar100_ce_validation_s42_20261107.csv) 遵循现有 schema；
accuracy 为 0–1 的完整验证集比例，不是官方测试精度。FLOPs 针对单张 1×3×32×32 输入，
仅计 Conv2d/Linear、1 MAC=2 FLOPs，排除 bias/BN/ReLU/pooling。
单 seed CE 结果不能建立蒸馏提升或估计多 seed 变异，也不能直接与论文测试精度比较。

教师在第 234 轮后续跑，学生在低电量停止后的第 195 轮后续跑；
逐段核对配置、实现/划分 SHA、保存状态 SHA，确认每项日志恰好覆盖 epoch 1–240，
并按完整曲线复核“accuracy 更高才替换，平手保留较早轮次”的 best 选择规则。
2026-11-07 重新加载两个 best.pt，在同一 MPS/float32、完整 5k 验证集复算，
accuracy 与 CE 均与记录完全一致；未训练、未读取官方测试集。
最终完成的运行 ID：

- Teacher：`cifar100-teacher-ce-baseline-s42-20261107T022352708765Z`（承接 `cifar100-teacher-ce-baseline-s42-20261106T075314145952Z`）。
- Student：`cifar100-student-ce-baseline-s42-20261107T071713049271Z`（承接 `cifar100-student-ce-baseline-s42-20261107T024811324541Z`）。

汇总只引用上述两条原始完成链；被中止的重复诊断运行不计入结果，原始记录均保留。
best.pt 均位于各自较早的运行目录，不能仅打包续跑目录。

| 交接/结果文件 | SHA-256 |
| --- | --- |
| Teacher best.pt | `a2ef1dd64b35c63ed98ae58e1d98162f2713a9e27e1b85b21f8113c23cd45929` |
| 最终原始 teacher_manifest.json | `79475a9d839fde3bd9093acc04e905510d3b8de9a9df16ed8d8ea759620270d4` |
| Student best.pt | `bb3459470cc20f2c4f566bd4e7ea5c9cb6cc49b1caa76efd4c93732571b6e7ab` |

本地技术复核、连续曲线、暂存 KD/DKD 配置与交接包存于 ignored
`outputs/dzh-week2-20261106/formal-ce-s42/`；不提交权重、原始日志或机器绝对路径。
交接包包括实际最佳教师、未改写的最终 manifest、两个来源目录的 config/split/metadata/environment/曲线及最终 summary。
接收端将 checkpoint/manifest 参数指向解包后的实际文件，并保留原 manifest 的发送方路径。
教师交接包已在 [PR #10 的交接记录](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/10#issuecomment-6863482471) 分享。

## 首轮正式蒸馏 Seed 42

2026-11-16，Classical KD 和 Full DKD 各完成 240 轮。两组共用已验收的 ResNet-32×4 教师、ResNet-8×4 学生架构和固定的 45,000/5,000 训练与验证划分。Classical KD 使用 CE/KD 权重 1/1，Full DKD 使用 CE/TCKD/NCKD 权重 1/1/8。两组的温度均为 4，蒸馏权重均线性预热 20 轮。

| 学生条件 | 设备 | 最佳轮次 | 最佳验证准确率 | 最佳轮次验证 CE | 第 240 轮验证准确率 | 相比 Student CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Student CE | MPS | 189 | 71.50% | 1.11316544 | 70.40% | — |
| Classical KD | v6e-1 TPU | 184 | 73.80% | 1.10189028 | 73.44% | +2.30 pp |
| Full DKD | v6e-1 TPU | 222 | 75.40% | 0.97464336 | 74.94% | +3.90 pp |

重新加载两组最佳权重后，在同一 TPU 上完整复算 5,000 张验证图，准确率和验证 CE 均与记录一致。教师同机复算为 78.52%。Full DKD 在这个 seed 下比 Classical KD 高 1.60 个百分点。CE 基线来自 MPS，表中差值为单种子验证集对比。

[正式结果 CSV](../results/cifar100_kd_dkd_validation_s42_20261116.csv) · [三组逐轮指标](../results/cifar100_student_curves_s42_20261116.csv) · [验证曲线](../results/cifar100_student_curves_s42_20261116.png)。

- 两组使用干净训练提交 `83e2debd91389226898f0ba125698bdf1b50a80a`，训练实现 SHA-256 为 `d6fd820096c3da2df180c008cedb2b1183efc5d6131da8877038a7397e871938`。
- 环境为 Python 3.12、PyTorch 2.14.1+cpu、TorchVision 0.29.1+cpu、TorchTPU 0.2.0、libtpu 0.0.52。训练为单芯片 float32，矩阵乘法精度 `highest`，无 AMP。
- 两组验证共用本页记录的教师权重、原始 manifest 和划分 SHA。Classical KD 最佳权重 SHA-256 为 `84cf38016ff48c257558a2a48216bbb47492f022efc1d65d32ca9908bae1e41b`，Full DKD 为 `51aa115aa15a551f3ff2c5e133bffd49153bff2f53315d9e1b41c953aaff6c58`。
- 两组的权重、逐轮原始日志、逐运行配置和复算记录保存在课程组存储的 `/mnt/group/cifar100-dzh-kd-dkd-s42/`。运行 ID 对照正式结果 CSV。表中准确率均来自固定验证集，官方测试集留待最终评估。

复现时，从仓库根目录运行。将已验收教师的 `best.pt` 和原始 `teacher_manifest.json` 放入
`checkpoints/cifar100/teacher-s42/`，并按本页校验。两个 YAML 使用仓库相对路径，可以在新机器上启动同一协议的运行。

```sh
python -m scripts.run_cifar100 --config configs/cifar100/kd_table1_agreed_s42_tpu.yaml --role student
python -m scripts.run_cifar100 --config configs/cifar100/full_dkd_agreed_s42_tpu.yaml --role student
```

## 第四周 Student CE TPU 复跑

2026-11-18，按 [#17](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/issues/17)
在 v6e-1 TPU 上完成 ResNet-8×4 Student CE 的 240 轮复跑。训练使用 seed 42、固定的
45,000/5,000 划分（split seed 42）、batch size 64，以及与 Classical KD 和 Full DKD
相同的 SGD、学习率日程和 TPU BatchNorm 修复。Student CE 从头训练，只使用标签和交叉熵。

| 学生条件 | 最佳轮次 | 最佳验证准确率 | 第 240 轮验证准确率 | 相比 TPU Student CE |
| --- | ---: | ---: | ---: | ---: |
| Student CE | 195 | 72.12% | 71.34% | — |
| Classical KD | 184 | 73.80% | 73.44% | +1.68 pp |
| TCKD-only | 161 | 67.74% | 67.14% | −4.38 pp |
| NCKD-only | 188 | 73.70% | 73.52% | +1.58 pp |
| Full DKD | 222 | 75.40% | 74.94% | +3.28 pp |

五组均在 v6e-1 TPU 上训练，表中是 seed 42 的固定验证集结果。两组分量消融来自
[#16](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/16)，使用独立的
训练代码指纹和 BatchNorm 补丁。四组蒸馏复用同一份冻结教师。官方测试集留待最终评估。

Student CE 的最佳模型在同一 TPU 上复算了完整的 5,000 张验证图，准确率为 72.12%，
验证交叉熵为 1.08109313。实际训练提交为 `83e2debd91389226898f0ba125698bdf1b50a80a`，
训练实现 SHA-256 为 `d6fd820096c3da2df180c008cedb2b1183efc5d6131da8877038a7397e871938`。
最佳权重 SHA-256 为 `5e4d70eafe5568fb7847fddfc35270ebf2693e51b9d77a9753fa6274c6257431`。
课程组存储的 `/mnt/group/cifar100-dzh-student-ce-s42-tpu-20261118/` 保存了原始配置和日志、
环境、检查点和复算记录。
[验证结果 CSV](../results/cifar100_student_ce_validation_s42_20261118.csv) ·
[240 轮指标 CSV](../results/cifar100_student_ce_curve_s42_20261118.csv)。

在同一课程 TPU 环境中，从仓库根目录复跑。

```sh
python -m scripts.run_cifar100 --config configs/cifar100/student_ce_agreed_s42_tpu.yaml --role student
```

## 损失约定

KD 为 `T² × KL(p_teacher || p_student)`，对类别求和、对样本取平均，教师 logits detach。TCKD 对目标/其余两类分布计算同样的 KL；NCKD 对 C−1 个非目标类的条件分布计算 KL。逐样本满足：

`KD = TCKD + (1 - p_teacher(target; T)) × NCKD`

所有目标保留正权重 CE。KD 显式配置 ce_weight/kd_weight；DKD 显式配置 ce_weight/tckd_weight/nckd_weight。TCKD-only/NCKD-only 的非活动系数必须为 0。蒸馏 warmup 为 min(epoch/warmup_epochs, 1)，0 表示不预热；它不缩放 CE。模板系数是参考提案，不代表后续实验已经定稿；不同目标的总损失不能直接比较大小。

TCKD 用 logsumexp 聚合其余类；NCKD 精确去掉目标 logits，而非有限常数遮罩。教师始终冻结、eval/no-grad；验证独立 generator，教师构造保留学生 RNG。不要把旧 RNG 行为或不同配置的日志拼接成一条曲线。

## 运行与恢复

先按[环境说明](environment.md)验证。以下为正式训练入口；运行前须由团队共同确认参数并将对应配置标记为 status: agreed。provisional 配置会在访问数据前被拒绝。

```sh
python -m scripts.run_cifar100 --config configs/cifar100/baseline_agreed_s42.yaml --role teacher
python -m scripts.run_cifar100 --config configs/cifar100/baseline_agreed_s42.yaml --role student
```

教师完成并经双方验收后，在本地蒸馏配置填入实际 checkpoint/manifest，再按已确认配置运行：

```sh
python -m scripts.run_cifar100 --config configs/cifar100/kd_table1_candidate.yaml --role student
python -m scripts.run_cifar100 --config configs/cifar100/dkd_reference.yaml --role student
```

已有数据时不加 --download。恢复同一角色/配置时加 `--resume outputs/<previous-run>/last.pt`，不要另起重复作业。Pilot 限一轮且不可恢复；development 最多五轮；`--stop-after-epoch` 可按原配置在轮次边界停止。

每个输出目录保存 config.yaml、split.json、metadata.json、environment.txt、metrics.jsonl、summary.json、best.pt/last.pt；教师另有 teacher_manifest.json。best.pt 是模型与配置，last.pt 另含优化器、日程、RNG 和 shuffle 状态。恢复要求配置、角色、划分、实现和教师文件校验值匹配，并在加载训练状态前确认旧 best.pt 存在且 SHA-256 匹配。生成每份教师清单前再次校验最佳模型，包括最终清单；文件缺失或变化时立即报错。恢复新建运行目录，最佳模型可能仍在之前的目录，以 summary.json 路径/SHA 为准。已作废的运行不得恢复或用作教师。

训练逐批检查有限损失/梯度，有限梯度不裁剪；验证检查有限 CE，检查点原子替换。CPU 已测试精确恢复，MPS 已测试续训；不保证跨设备/版本逐位一致。

当前只支持单设备，无混合精度/分布式实现。CUDA 必须在已获准的目标设备用 [cuda_smoke.yaml](../configs/cifar100/cuda_smoke.yaml) 预检；不能把 MPS 速度换算成云费用。TPU 使用下述独立试跑入口。API、远程 GPU/TPU、持久化存储与停机预算需先确认；训练脚本不管理云账单。

## 课程 TPU 实机检查

11 月 6 日的三次申请均未分配到 TPU。11 月 15–16 日在 `europe-west4-a` 的 Flex-start v6e-1
完成了 CPU 对照、断点测试、计时以及上述两组正式实验。课程 TPU 的报价与容量以课程服务返回为准。

设备必须显式设为 tpu，使用独立 Linux/TorchTPU 环境；auto 不会选择 TPU，也不会在 TPU 出错时退回 CPU。
参考 [TorchTPU 安装](https://torchtpu.readthedocs.io/en/latest/get_started_on_a_vm/)、
[公开 API](https://torchtpu.readthedocs.io/en/latest/api_reference/) 与
[数值精度](https://torchtpu.readthedocs.io/en/latest/numerical_precision/)。
TorchTPU 对 float32 的默认 MXU 精度可能低于本项目约定，因此显式使用 highest，保持 float32、无 AMP，记录实际包版本。
硬件、软件和实现指纹的改变必须记录，不能拼接旧 MPS 曲线。运行中的本地教师继续使用其冻结副本。

在 TPU VM 的 Python 3.12 虚拟环境中，以下命令使用首轮实验的核心依赖版本。

```sh
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt torch_tpu==0.2.0 libtpu==0.0.52
python -m pip check
```

先用 [tpu_smoke.yaml](../configs/cifar100/tpu_smoke.yaml) 做两批接线，或运行
[完整试跑检查](../scripts/check_cifar100_tpu.py)：

```sh
python -m scripts.check_cifar100_tpu --download \
  --output /mnt/group/kd-tpu-trial-UNIQUE_ID --data-root data
```

检查入口按固定容差比较 CPU/TPU 五种目标的损失与学生梯度、两种 ResNet 输出、学生模型梯度，
并验证学生 BatchNorm 训练后的运行统计量、推理输出、TPU RNG/SGD 检查点恢复和 CPU 可移植保存。
实机发现 TorchTPU 的训练归一化输出和梯度能够通过对照，而部分 BatchNorm 运行统计量停留在初始值。
ResNet 在 TPU 训练时显式更新这些统计量，使用与 PyTorch 一致的无偏方差和动量；冻结教师走评估路径。
沿用 45k/5k、split SHA、seed 42、batch 64、优化器和损失系数；不读官方测试集，不改变损失公式。
计时使用两批 pilot 教师，再对 CE/KD/DKD 各做两轮 development：第一轮包含首次编译，第二轮用于稳态外推。
该教师无研究质量资格，所有结果均非正式；不能据此比较方法精度或代替后续完整教师。
--smoke-only 将学生检查也限制为两批且不外推运行费用。

CPU 保存的模型/优化器及 TPU RNG 状态支持同实现/配置的恢复；不允许将旧 MPS 中途断点
绕过配置/代码校验接到 TPU。新增后端改变实现指纹，旧运行应使用其原代码副本恢复。
本地完整教师在结束并验收后，可通过保留原 manifest/config/SHA 的交接流程另用于 TPU 学生；试跑不需要上传它。
课程项目会话会删除机器磁盘，完成的日志/检查点和报告须保存在 /mnt/group，并在停机前核对下载副本。

## 教师交接

1. 完成全部配置轮数后审阅曲线和完整验证指标；能加载不等于教师质量合格。Pilot/development 教师仅允许显式标记的接线检查，正式 baseline 拒绝它们。
2. 确认私有存储位置与上传授权后，分享 best.pt、原始 teacher_manifest.json、config.yaml、split.json、metrics.jsonl、metadata.json、environment.txt；last.pt 另作恢复备份。普通 Git 不保存权重。
3. Git 中只记访问说明、checkpoint/manifest SHA、架构、seed、配置/划分/代码来源、完成/最佳轮次与验证指标。接收端先校验 SHA，再设置本地 teacher_checkpoint/teacher_manifest，保持 allow_unvalidated_teacher: false。
4. 不为修正机器路径而改写原 manifest/config；loader 按实际文件 SHA 校验。NK 与 DZH 记录相同教师和划分 SHA；不删除被后续运行引用的旧最佳模型。

接收方使用[教师验收入口](../scripts/verify_cifar100_teacher.py)。先从发送方取得
checkpoint SHA、原始 manifest SHA 和双方确认的最低 accuracy；不要只对收到的文件计算
新 SHA 后把它当作发送方校验值。路径由接收方传入，原清单中的发送方绝对路径无需改写。
命令中的大写值必须替换为实际交接值，MINIMUM_ACCURACY 是 0–1 的比例：

```sh
python -m scripts.verify_cifar100_teacher \
  --config configs/cifar100/dkd_reference.yaml \
  --checkpoint /actual/local/best.pt \
  --manifest /actual/local/teacher_manifest.json \
  --split /actual/local/split.json \
  --checkpoint-sha256 CHECKPOINT_SHA256_FROM_SENDER \
  --manifest-sha256 MANIFEST_SHA256_FROM_SENDER \
  --minimum-accuracy MINIMUM_ACCURACY \
  --output outputs/teacher-receipt/verification.json
```

入口不下载数据、不读官方测试集；它核对两个 SHA、完整训练状态、保存/本机划分、
模型/config 与原清单的一致性，再冻结模型并完整复算验证集。
accuracy 容差为一张验证图片（5k 时 0.0002）；CE 容差为 rtol=1e-4、atol=1e-5，
失败须调查，不自动放宽。复算 accuracy 仍必须达到双方确认的门槛。
最后再次核对原始教师文件未改变，写入一个全新本地 JSON，不覆盖旧验收记录。
仍需人工审阅完整曲线、metadata、environment 和代码来源；通过工具不代替共同批准。
显式加 --allow-development 仅可验开发接线，输出永远不会把它认证为正式教师。

交接前打包完整来源文件；如 best.pt 位于更早的恢复目录，按 summary.json 指向的实际路径
取文件，并附上连续运行/恢复链的全部 metrics.jsonl。上传位置和实际上传需先获授权。
NK 收到同一包后运行上述命令，把两个 SHA、split SHA、复算指标和确认结果交回 DZH。
只有双方验收后，才在各自本地 KD/DKD/分量配置中填 teacher_checkpoint/teacher_manifest，
保持 allow_unvalidated_teacher: false。没有已验证完整教师时，不填假路径或复用开发教师。

## 验证与参考

在统一环境运行 `python -m pytest -q`、`python -m scripts.smoke`。单元测试覆盖损失值/梯度、划分、教师冻结、错误来源、非有限值、缺失/损坏最佳模型和恢复。历史验证JSON与计时记录保留在原提交及本地outputs归档，不再逐次加入Git；这些不是正式研究结果。

MDistiller 固定版本 `a08d46f10d6102bd6e3f258ca5ac880b020ea259`：[模型](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/models/cifar/resnet.py)、[KD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/KD.py)、[DKD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/DKD.py)、[参考系数](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/engine/cfg.py)、[日程](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/configs/cifar100/dkd/res32x4_res8x4.yaml)。署名与许可见 [third_party/mdistiller.LICENSE](../third_party/mdistiller.LICENSE)。项目保留验证集，与上游评估协议不同，发表精度不可直接对比。
