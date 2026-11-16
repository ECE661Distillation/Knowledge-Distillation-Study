# CIFAR-10 Reverse KD（ke）

研究较小的 **ResNet-20 教师是否能提升 ResNet-56 学生**。比较三组：teacher CE、student CE、student CE+KD。先完成开发检查，再确定正式实验参数；不预设 KD 有提升。

## 模型与数据

模型依据 [ResNet 原论文 §4.2](https://arxiv.org/abs/1512.03385)，采用标准 CIFAR 宽度，不能与 CIFAR-100 的 x4 模型混用：

| 模型 | 各阶段残差块数 | 通道 | 10类参数量（含BN仿射参数） |
| --- | --- | --- | --- |
| ResNet-20 | 3/3/3 | 16/32/64 | 269,722 |
| ResNet-56 | 9/9/9 | 16/32/64 | 853,018 |

输入 `[N,3,32,32]`，输出原始 logits `[N,10]`。使用 Conv-BN-ReLU-Conv-BN 的 post-activation block；Option A shortcut 以stride-2隔点采样并在通道两侧对称补零，不增加参数。Conv无bias，Kaiming normal fan_out；BN weight=1/bias=0；Linear normal std=0.01/bias=0。没有ImageNet max-pool或输出softmax，不承诺兼容外部预训练state-dict。

`src/data/cifar10.py` 仅使用官方训练集，通过 `src/data/splits.py` 固定分层划分训练/验证。训练可随机crop/flip，验证不随机增强；mean/std/augment由配置显式指定。划分索引与hash保存到本地，官方测试集不参与选参。

## 代码入口与共享接口

- `src/models/cifar_resnet.py`：`resnet20()` / `resnet56()`；直接从该模块导入。
- `scripts/run_cifar10.py`：薄入口，复用 `scripts/run_cifar100.py` 的组装与epoch循环，显式选择CIFAR-10。
- 共享 `src/train.py`、`src/evaluate.py`、`src/losses/`、`src/checkpoint.py`：训练、评估、CE/KD与恢复，不另写一套。
- `src/teacher.py`：通过显式dataset/architecture/num_classes/model_factory支持ResNet-20；继续校验来源、权重hash、划分、完整验证和预处理。
- `tests/test_cifar10_models.py`、`tests/test_cifar10_pipeline.py`：模型与接入测试。

共享改动需zhonghan review：CIFAR划分helper提取到splits.py（旧导入和CIFAR-100索引/hash保留）；教师与CIFAR运行器新增可选关键字，默认CIFAR-100行为保留；源码指纹增加CIFAR-10依赖。MNIST代码未修改。

**恢复兼容性**：旧last.pt可能因共享源码指纹变化而拒绝在新版本恢复；保留旧运行并使用对应代码版本续跑，不绕过检查。不要删除被恢复运行引用的best checkpoint。

## 快速验证

从仓库根目录运行，无需下载数据：
```sh
conda activate ece661-kd
python -m scripts.check_environment
python -m pytest -q
python -m scripts.smoke_cifar10_models --device cpu
# MPS可用时可将cpu换成mps
```

真实图片有界检查（首次需要下载时加 `--download`）：
```sh
python -m scripts.check_cifar10_real_data --download
```

该脚本运行CPU教师CE、CPU/MPS学生CE与KD，每次仅训练/验证各2个batch、batch=4；另用20张真实增强图片检查CPU恢复。已完成本机真实图片CE/KD与CPU恢复检查；当前测试项数以执行结果为准。小样本准确率/耗时不能代表正式效果或完整epoch速度；MPS不声称逐位重放。

## 单独运行 CE / KD pilot

```sh
python -m scripts.run_cifar10 --config configs/cifar10/ce_pilot.yaml --role teacher --download
python -m scripts.run_cifar10 --config configs/cifar10/ce_pilot.yaml --role student
```

教师输出目录含 `best.pt` 和 `teacher_manifest.json`。准备本地KD配置：
```sh
cp configs/cifar10/kd_pilot.yaml outputs/kd_pilot.local.yaml
```

编辑本地文件：teacher_checkpoint填写教师manifest中的checkpoint_path，teacher_manifest填写该manifest实际路径。然后运行：
```sh
python -m scripts.run_cifar10 --config outputs/kd_pilot.local.yaml --role student
```

pilot教师只允许显式开启allow_unvalidated_teacher的非正式检查，不能用于baseline。需要MPS时修改本地配置的device。pilot默认归一化0.5、seed42、lr0.01、T4和权重等都只是调试设置，非团队已确认参数。

## 正式实验前

确认 `configs/cifar10/baseline_reference.yaml` 中的划分、预处理、seed列表、优化器/调度、batch/epoch；模板为CE且仍为provisional，KD参数另按 `kd_pilot.yaml` 的字段结构制定正式配置。还需确认温度/权重/warmup及教师质量要求。CE/KD学生应匹配初始化、数据顺序/增强、更新预算和模型选择规则；教师eval/frozen/no-grad并只访问训练部分。共享KD使用 `T² KL(teacher || student)`、batch mean归约，CE/KD独立加权。

后续：配对多 seed 实验、CIFAR-100 分量消融、最终测试集评估。

## 本轮候选配置与训练前检查

`configs/cifar10/ce_candidate.yaml` 共用于 Teacher CE 和 Student CE；
`configs/cifar10/kd_candidate.yaml` 用于 Student KD。两者都是尚未批准的
`purpose: baseline`、`status: provisional`，当前正式入口会拒绝启动。

| 设置 | 本轮提案（须确认） |
| --- | --- |
| 数据 | 官方训练集固定分层 45,000/5,000；split seed 42；不访问测试集 |
| 预处理 | 沿用 pilot 的 mean/std=0.5；训练 crop/flip，验证无随机增强 |
| 训练 | MPS，batch 128，200 epochs，SGD lr=0.1、momentum=0.9、weight decay=0.0001 |
| 调度 | 第 100/150 epoch 后学习率乘 0.1 |
| 首轮 seed | 42；重复实验另行约定，不能把一个 seed 当成稳定结论 |
| KD | CE weight=1、KD weight=1、T=4、无 warmup；只接收完整且验证通过的 CE 教师 |
| 模型选择 | 复用 runner：按完整验证集最高 accuracy 保存 best；同分保留较早 checkpoint |

参考核对：[CIFAR ResNet trainer.py 固定版本 d5489e8](https://github.com/akamaster/pytorch_resnet_cifar10/blob/d5489e8995e81e91ce6b1d69dcc98ad579b0b153/trainer.py)
支持上述 200 epochs、batch 128、SGD 参数和 100/150 衰减日程；本 runner 在每轮
训练结束后 step，因此 epochs 1–100/101–150/151–200 的 lr 分别是 0.1/0.01/0.001。
这是实现参考的日程；[He 等原论文 §4.2](https://arxiv.org/pdf/1512.03385)
在 32k/48k iterations 衰减，64k iterations 停止。本项目 45k、batch 128 时每轮
352 次更新，200 epochs 共 70,400 次更新，衰减在 35,200/52,800 次后，非精确复现。

差异：参考实现用全部 50k 训练图及官方测试集验证，并用 ImageNet mean/std；
本项目保留 5k 验证集、mean/std=0.5，不访问测试集。两者都有 pad=4 的随机 crop
和 p=0.5 的水平 flip，但本项目先 crop 后 flip，参考次序相反；本项目 num_workers=0、
MPS，参考 CUDA/多 worker。这些选择改变了更新次数、随机序列及数值行为。

KD 使用 [Hinton 等 §2](https://arxiv.org/pdf/1503.02531) 的温度匹配与 T² 梯度缩放；
代码等价于 [MDistiller KD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/KD.py)
的 batch-mean KL(teacher || student)。T=4、CE/KD=1/1、无 warmup 是本项目候选值；
上述 CE 训练参考没有确立这组 reverse KD 参数，不能据此声称已验证其最优性。

Student CE/KD 共用 ResNet-56、训练/划分 seed、预处理、优化器、调度及模型选择规则。
共享 runner 在构造学生后通过 fork_rng 加载冻结教师，隔离教师构造对学生 RNG 的影响；
shuffle 有独立 generator，num_workers=0。CPU/MPS 合成图片接入测试分别核对实际初始
state_dict、增强后的输入及标签顺序完全相同，不只比较 seed 字段。
这不保证跨设备逐位一致，也不要求两组在参数更新后预测一致。
seed 42 已按下文协议完成；重复实验的 seed 列表与预算待确认。
候选值不修改已有 pilot、旧 checkpoint 或历史结果。

新增的短时测量入口复用本项目的数据增强、训练梯度检查、SGD 和验证函数：

```sh
python -m scripts.profile_cifar10 --config configs/cifar10/ce_candidate.yaml \
  --role teacher --steps 3 --warmup 1 --validation-steps 2 --max-seconds 45 \
  --output outputs/cifar10-teacher-timing.json
```

学生 CE 使用 `--role student`；学生 KD 换成 `kd_candidate.yaml`。
已有输出不会覆盖，不下载数据，不写模型权重。KD 只使用**未训练的冻结教师**测计算开销，
没有教师质量或精度含义。预算在 batch 间检查，正在执行的设备操作可能超过时限。
少量 batch 外推不包含 checkpoint I/O、持续温升、冷启动或不同硬件差异。

已获 Ke 许可并完成教师/学生各 3 个完整 epoch 的 development 检查，
每轮使用完整训练/验证划分；loss/梯度、checkpoint 校验及状态加载检查通过。
状态加载检查未追加训练，不声称验证了 MPS 逐位重放。这些运行仍不属于正式结果，
日志和权重保留在本地 `outputs/`，验证摘要见 PR。
不要通过更改配置或源码绕过已有 checkpoint 的恢复一致性检查。

数据、权重、原始日志、临时计划与验证JSON保存在被忽略的 `data/`、`checkpoints/`、`outputs/`；PR只需简述测试范围、结果和限制，不逐次提交过程记录。

## 首轮正式结果（seed 42）

三组均在 MPS 上完成 200 轮，使用同一 45,000/5,000 固定训练/验证划分，
训练提交为 `a3c1345`。学生 CE 与 KD 共用 ResNet-56、初始化 seed 42、
增强及优化日程。KD 使用冻结的 ResNet-20 最佳权重，T=4、CE/KD 权重各 1，
无蒸馏预热。按验证准确率选最佳权重，同分保留较早轮次。

| 条件 | 最佳验证准确率 | 最佳轮次 | 最后一轮验证准确率 | 累计轮次用时 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-20 教师 CE | 91.90% | 179 | 91.28% | 48.6 分钟 |
| ResNet-56 学生 CE | 93.36% | 185 | 93.10% | 115.8 分钟 |
| ResNet-56 学生 KD | 93.28% | 200 | 93.28% | 129.4 分钟 |

KD 的最佳验证准确率低 0.08 个百分点（5,000 张中相差 4 张）。
这次单 seed 比较未显示最佳验证准确率提升，需配对重复才能评估稳定性。
三组均未使用官方测试集。

[结果 CSV](../../results/cifar10_reverse_kd_validation_s42.csv)记录最佳验证准确率
（0–1）、参数量、推理 FLOPs 和训练来源。FLOPs 按单张图片的 Conv2d/Linear
计算，1 MAC = 2 FLOPs。CSV 的 `config_path` 指向原运行的本地配置快照，
可凭 `run_id` 与本地日志配对。权重和逐轮曲线数据保存在本地。

## 配对重复（seed 43）

两组学生训练均完成 200 轮。学生初始化和 shuffle 使用 seed 43，数据划分、
训练代码和超参数沿用 seed 42。KD 复用同一个冻结的 seed 42 教师。

| 学生 seed | CE 最佳验证准确率（轮次） | KD 最佳验证准确率（轮次） | KD − CE |
| --- | ---: | ---: | ---: |
| 42 | 93.36%（185） | 93.28%（200） | −0.08 个百分点 |
| 43 | 93.50%（144） | 93.56%（128） | +0.06 个百分点 |

两次配对差异都很小，方向不一致。当前结果不足以判断 KD 是否有稳定提升。
两组均只使用训练集内划出的验证数据。[Seed 43 结果 CSV](../../results/cifar10_reverse_kd_validation_s43.csv)
