# CIFAR-100 协作与运行

DZH 负责教师/学生 CE 基线、KD、完整 DKD与教师共享；NK 负责 TCKD/NCKD 消融。复用同一套模型、划分、教师和训练循环，仅通过配置选择目标。

## 配置与接口入口

| 路径 | 用途与状态 |
| --- | --- |
| [baseline_reference.yaml](../configs/cifar100/baseline_reference.yaml) | 缺省参数的 CE 模板；补齐并确认后才可用于正式运行 |
| [baseline_candidate.yaml](../configs/cifar100/baseline_candidate.yaml) | CE 候选配置，status: provisional；须与所有正式训练参数一起由团队确认 |
| [baseline_agreed_s42.yaml](../configs/cifar100/baseline_agreed_s42.yaml) | 2026-11-06 用户确认已与 NK 共同同意，授权本机依次启动 seed-42 Teacher CE / Student CE 各 240 轮；数值与候选相同，仅状态及输出目录不同 |
| [kd_table1_candidate.yaml](../configs/cifar100/kd_table1_candidate.yaml) | 与 NK PR #9 相同的 Table 1 KD 候选；CE/KD=1/1、20 轮预热 |
| [dkd_reference.yaml](../configs/cifar100/dkd_reference.yaml) | 已补齐与 CE 候选相同的首个 seed、划分、设备和日程；完整 DKD，仍为 provisional，教师路径待交接 |
| [kd_reference.yaml](../configs/cifar100/kd_reference.yaml) | 单独保留的 0.1 CE + 0.9 KD、无预热模板；不是 Table 1 对照 |
| [baseline_pilot.yaml](../configs/cifar100/baseline_pilot.yaml)、[baseline_runtime_check.yaml](../configs/cifar100/baseline_runtime_check.yaml)、[student_development.yaml](../configs/cifar100/student_development.yaml) | 小批量/完整单轮/三轮开发检查，均不是正式基线 |
| [模型](../src/models/resnet.py)、[数据](../src/data/cifar100.py)、[损失组合](../src/losses/objective.py) | ResNet-32x4/8x4、固定划分及 CE/KD/DKD/分量目标 |
| [运行入口](../scripts/run_cifar100.py)、[架构说明](architecture.md) | 配置校验、共享循环、教师与恢复接口 |

参数以 YAML 为准。候选配置使用官方训练集分层 45,000/5,000 划分，训练/划分种子均为 42；正式划分、种子、日程及损失系数须由团队共同定稿。验证无随机增强，官方测试集不用于选参。

共享 split SHA-256：`f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78`。教师只看训练部分；在全部 50,000 张图片上训练的外部教师已见过本项目验证集，不能直接替换。

## 第二周：DZH 与 NK 的对接

按 [NK 的第二周计划及配置提案（PR #9）](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/9)
准备。DZH 已完成配置对齐、教师验收入口与集成检查；用户随后确认与 NK 已共同同意并授权首个 seed 的本机 CE 训练，实际教师交接仍待完整训练与验收。
本分支的 Table 1 KD 文件沿用 NK 的原文件，不修改他的 CIFAR-10、TCKD/NCKD 文件，也不合并他的 PR。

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
| TCKD-only | CE + w(e) × TCKD | tckd_candidate.yaml / NK PR #9 |
| NCKD-only | CE + w(e) × NCKD | nckd_candidate.yaml / NK PR #9 |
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
教师最低验证 accuracy 尚未给出，后续接收验收前必须明确；本次授权不自动启动
KD/DKD/分量条件或额外学生 seeds，也不上传教师权重。

执行顺序：先集成并通过全部测试；本机 GPU 上顺序测量 teacher CE、student CE，
避免两个任务争抢 8GB 统一内存。确认正式预算后先训练独立 teacher CE 和 student CE；
教师完成 240 轮并通过验收后，DZH 接 KD/Full DKD，NK 接 TCKD/NCKD。
共享参数、训练实现或依赖变更后重新检查兼容性；不绕过恢复身份校验。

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

## 课程 TPU 的有界试跑

用户已批准先用课程单芯片 v6e-1 的 1–2 小时试跑做兼容性与计时验证。
本次按默认 Flex-start 申请两小时，报价 $1.35/h、预留上限 $2.70；不自动延长，结束需停止会话。
报价取决于课程后台，不能把该价格当作其他云账户价格或把 Mac 耗时当作 TPU 耗时。
key 只用于课程服务，不能加入源码、配置、报告或 Git；SSH 私钥及原始试跑记录留在 ignored outputs。

设备必须显式设为 tpu，使用独立 Linux/TorchTPU 环境；auto 不会选择 TPU，也不会在 TPU 出错时退回 CPU。
参考 [TorchTPU 安装](https://torchtpu.readthedocs.io/en/latest/get_started_on_a_vm/)、
[公开 API](https://torchtpu.readthedocs.io/en/latest/api_reference/) 与
[数值精度](https://torchtpu.readthedocs.io/en/latest/numerical_precision/)。
TorchTPU 对 float32 的默认 MXU 精度可能低于本项目约定，因此显式使用 highest，保持 float32、无 AMP，记录实际包版本。
硬件、软件和实现指纹的改变必须记录，不能拼接旧 MPS 曲线。运行中的本地教师继续使用其冻结副本。

先用 [tpu_smoke.yaml](../configs/cifar100/tpu_smoke.yaml) 做两批接线，或运行
[完整试跑检查](../scripts/check_cifar100_tpu.py)：

```sh
python -m scripts.check_cifar100_tpu --download \
  --output /mnt/group/kd-tpu-trial-UNIQUE_ID --data-root data
```

检查入口按固定容差比较 CPU/TPU 五种目标的损失与学生梯度、两种 ResNet 输出、学生模型梯度，
并验证 TPU RNG/SGD 检查点恢复及 CPU 可移植保存。只有这些检查通过才继续实际数据计时。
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
