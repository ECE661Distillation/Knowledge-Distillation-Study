# CIFAR-100 协作与运行

DZH 负责教师/学生 CE 基线、KD、完整 DKD与教师共享；NK 负责 TCKD/NCKD 消融。复用同一套模型、划分、教师和训练循环，仅通过配置选择目标。

**当前（2026-10-28）：仅交付代码/配置供 review，不继续训练。** 教师保留 46/240 轮断点，学生未启动；尚无完成训练并通过质量审阅的正式教师。后续训练须有用户新指令，旧启动记录不是实时状态。

## 配置与接口入口

| 路径 | 用途与状态 |
| --- | --- |
| [baseline_candidate.yaml](../configs/cifar100/baseline_candidate.yaml) | 首组 CE 参数，已标记 agreed；DZH 转述 NK 确认，见[确认记录](../results/week1_protocol_confirmation_20261027.json) |
| [kd_reference.yaml](../configs/cifar100/kd_reference.yaml)、[dkd_reference.yaml](../configs/cifar100/dkd_reference.yaml) | 蒸馏模板，仍为 provisional；须确认参数并填教师路径 |
| [baseline_pilot.yaml](../configs/cifar100/baseline_pilot.yaml)、[baseline_runtime_check.yaml](../configs/cifar100/baseline_runtime_check.yaml)、[student_development.yaml](../configs/cifar100/student_development.yaml) | 小批量/完整单轮/三轮开发检查，均不是正式基线 |
| [模型](../src/models/resnet.py)、[数据](../src/data/cifar100.py)、[损失组合](../src/losses/objective.py) | ResNet-32x4/8x4、固定划分及 CE/KD/DKD/分量目标 |
| [运行入口](../scripts/run_cifar100.py)、[架构说明](architecture.md) | 配置校验、共享循环、教师与恢复接口 |

参数以 YAML 为准，不在多份文档中重复维护。首组 CE 使用官方训练集分层 45,000/5,000 划分，训练/划分种子均为 42；后续比较的三个种子仍待定。验证无随机增强，官方测试集不用于选参。

共享 split SHA-256：`f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78`。教师只看训练部分；在全部 50,000 张图片上训练的外部教师已见过本项目验证集，不能直接替换。

## 损失约定

KD 为 `T² × KL(p_teacher || p_student)`，对类别求和、对样本取平均，教师 logits detach。TCKD 对目标/其余两类分布计算同样的 KL；NCKD 对 C−1 个非目标类的条件分布计算 KL。逐样本满足：

`KD = TCKD + (1 - p_teacher(target; T)) × NCKD`

所有目标保留正权重 CE。KD 显式配置 ce_weight/kd_weight；DKD 显式配置 ce_weight/tckd_weight/nckd_weight。TCKD-only/NCKD-only 的非活动系数必须为 0。蒸馏 warmup 为 min(epoch/warmup_epochs, 1)，0 表示不预热；它不缩放 CE。模板系数是参考提案，不代表后续实验已经定稿；不同目标的总损失不能直接比较大小。

TCKD 用 logsumexp 聚合其余类；NCKD 精确去掉目标 logits，而非有限常数遮罩。教师始终冻结、eval/no-grad；验证独立 generator，教师构造保留学生 RNG。不要把旧 RNG 行为或不同配置的日志拼接成一条曲线。

## 运行与恢复

先按[环境说明](environment.md)验证。完整训练命令仅在用户明确恢复后执行：

```sh
python -m scripts.run_cifar100 --config configs/cifar100/baseline_candidate.yaml --role teacher
python -m scripts.run_cifar100 --config configs/cifar100/baseline_candidate.yaml --role student
```

已有数据时不加 --download。恢复同一角色/配置时加 `--resume outputs/<previous-run>/last.pt`，不要另起重复作业。Pilot 限一轮且不可恢复；development 最多五轮；`--stop-after-epoch` 可按原配置在轮次边界停止。

每个输出目录保存 config.yaml、split.json、metadata.json、environment.txt、metrics.jsonl、summary.json、best.pt/last.pt；教师另有 teacher_manifest.json。best.pt 是模型与配置，last.pt 另含优化器、日程、RNG 和 shuffle 状态。恢复要求配置、角色、划分、实现和教师文件校验值匹配；新建运行目录并保留旧目录。最佳模型可能来自之前的恢复目录，以 summary.json 路径/SHA 为准。

训练逐批检查有限损失/梯度，有限梯度不裁剪；验证检查有限 CE，检查点原子替换。CPU 已测试精确恢复，MPS 已测试续训；不保证跨设备/版本逐位一致。

当前只支持单设备，无混合精度/分布式实现。CUDA 必须在已获准的目标设备用 [cuda_smoke.yaml](../configs/cifar100/cuda_smoke.yaml) 预检；不能把 MPS 速度换算成云费用。API、远程 GPU/TPU、持久化存储与停机预算需先确认；脚本不管理云账单。

## 教师交接

1. 完成全部配置轮数后审阅曲线和完整验证指标；能加载不等于教师质量合格。Pilot/development 教师仅允许显式标记的接线检查，正式 baseline 拒绝它们。
2. 确认私有存储位置与上传授权后，分享 best.pt、原始 teacher_manifest.json、config.yaml、split.json、metrics.jsonl、metadata.json、environment.txt；last.pt 另作恢复备份。普通 Git 不保存权重。
3. Git 中只记访问说明、checkpoint/manifest SHA、架构、seed、配置/划分/代码来源、完成/最佳轮次与验证指标。接收端先校验 SHA，再设置本地 teacher_checkpoint/teacher_manifest，保持 allow_unvalidated_teacher: false。
4. 不为修正机器路径而改写原 manifest/config；loader 按实际文件 SHA 校验。NK 与 DZH 记录相同教师和划分 SHA；不删除被后续运行引用的旧最佳模型。

## 验证证据与参考

- [首次模型/损失参照与测速](../results/cifar100_week1_checks.json)、[Python 3.11 环境补验](../results/team_environment_recheck_20261026.json)：72 项 CPU 测试、smoke、真实 CE/KD/DKD 小批量检查。
- [早期开发趋势与恢复](../results/compute_preflight_20261026.json) 使用 Python 3.12.14；[统一环境单轮测速](../results/week1_runtime_20261027.json) 使用 3.11.15。保留各自环境来源；均非最终研究结论。
- [原启动快照](../results/week1_baselines_launch_20261027.json) 仅证明当时启动与首轮断点，不代表任务现在运行或已经完成。原始日志、模型和本机控制文件保留在被忽略的 outputs/。

MDistiller 固定版本 `a08d46f10d6102bd6e3f258ca5ac880b020ea259`：[模型](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/models/cifar/resnet.py)、[KD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/KD.py)、[DKD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/DKD.py)、[参考系数](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/engine/cfg.py)、[日程](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/configs/cifar100/dkd/res32x4_res8x4.yaml)。署名与许可见 [third_party/mdistiller.LICENSE](../third_party/mdistiller.LICENSE)。项目保留验证集，与上游评估协议不同，发表精度不可直接对比。
