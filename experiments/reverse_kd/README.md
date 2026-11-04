# CIFAR-10 Reverse KD（ke）

研究较小的 **ResNet-20 教师是否能提升 ResNet-56 学生**。比较三组：teacher CE、student CE、student CE+KD。先完成开发检查，再确定正式实验参数；不预设 KD 有提升。

## 本阶段交付

NK 的 **NK-01/02/03/04**、日期与验收见 [final 计划](../../docs/final_plan.md)。先定 CIFAR-10 正式 CE/KD 配置和完整 epoch 容量，再交付完整教师及配对学生 CE/KD；先完成 1 个配对 seed，目标 3 个。接入 DZH 牵头的最终评估入口，在验证选模冻结后评估完整官方测试集，并提交有来源的比较图和讲述。

同时与 DZH 对齐 CIFAR-100 教师交接及完整 DKD 配方，按相同教师/划分/seed 做 TCKD-only、NCKD-only；消融只改变活动分量。等 CIFAR-100 教师时可继续本方向工作。已有真实图片有界检查只是流程验证，不能充当正式 reverse KD 结果。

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

待完成：有代表性的更长开发运行与速度测量、完整教师和配对多seed实验、CIFAR-100分量消融协议、最终测试集评估。

数据、权重、原始日志、临时计划与验证JSON保存在被忽略的 `data/`、`checkpoints/`、`outputs/`；PR只需简述测试范围、结果和限制，不逐次提交过程记录。
