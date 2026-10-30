# CIFAR-10 reverse KD：数据与共享训练入口

## 这一步完成了什么

2026-10-29：ke-dev 合入 main `9c876db`（包含 CIFAR-100 PR #4 和 MNIST PR #6），保留此前的 ResNet20/56 与方案。README 的文字冲突已结合双方内容解决；没有重置个人分支，也没有改动队友远程分支。

这次新增 CIFAR-10 数据和薄入口，复用既有训练、评估、目标函数、checkpoint、教师来源校验及运行记录。此前合成检查只验证流程；现已追加真实图片pilot和小子集恢复检查，仍未开始正式训练。

## 从配置到结果，代码怎样连接

```text
configs/cifar10/*.yaml
       ↓
scripts/run_cifar10.py：指定 dataset_name=cifar10
       ↓
scripts/run_cifar100.py：复用的 CIFAR 运行组装和 epoch 循环
       ├── data/cifar10.py → data/splits.py：训练/验证数据、索引与hash
       ├── models/cifar_resnet.py：teacher=resnet20 / student=resnet56
       ├── teacher.py：验证教师来源、权重hash、划分和预处理
       ├── losses/objective.py、kd.py：CE 或 CE+KD
       ├── train.py / evaluate.py：训练、验证
       └── checkpoint.py / utils.py：恢复状态、最佳权重与原子保存
```

`run_cifar100.py` 保留原路径和默认行为，以兼容 zhonghan 的调用与测试；新增显式 dataset_name 参数供薄入口选择 CIFAR-10。没有复制训练循环，也没有另外写一份KD。后续若整理通用文件名，要另行协调迁移，不在此次接入中重构所有入口。

## 数据加载负责什么

`src/data/cifar10.py` 只构建 CIFAR10(train=True)，从官方训练部分分出验证集，不打开官方测试集。训练变换可选择4像素padding随机crop和水平翻转；验证仅ToTensor与归一化。mean/std/augment必须在配置里明写，不能继承CIFAR-100的归一化。

共享 `src/data/splits.py` 保留原先的逐类shuffle/round划分算法。dataset名称参与manifest摘要，CIFAR-10与100不会误用同一身份。`src/data/cifar100.py` 仍导出原有helper名字；已有CIFAR-100索引/manifest hash通过固定样例回归验证未改变。没有改MNIST的划分方式，避免变动yanpei的已记录实验。

CE和KD配置中若保持相同seed、模型和数据设置，学生初始状态一致；教师构造隔离随机状态。正式配对还需保持相同训练预算、增强、优化器和模型选择规则。

## 共享接口改动（需zhonghan review）

| 文件 | 本次变化 | 保持兼容的部分 |
| --- | --- | --- |
| `src/data/cifar100.py`、`src/data/splits.py` | 提取已有CIFAR划分与manifest保存，加dataset关键字 | 原导入路径/默认cifar100/hash算法保留 |
| `src/teacher.py` | read_teacher_spec新增dataset/architecture/num_classes关键字；load_teacher新增model_factory | 无参数时仍为CIFAR-100/ResNet32x4；hash、正式教师、split和完整验证检查保留 |
| `scripts/run_cifar100.py` | validate_config/run新增dataset_name，选择数据和模型、写对应教师manifest | 原CLI仍只接CIFAR-100；原监督/KD/DKD行为、恢复与日志机制复用 |
| `src/provenance.py` | 指纹包含split helper；支持CIFAR-10模型/入口/数据 | 继续拒绝在实现指纹变化后静默恢复 |

CIFAR-10还检查教师训练配置的preprocessing与学生配置一致。不能通过关闭来源检查绕过不兼容。

**恢复注意**：共享源码发生变化，因此旧实现生成的last.pt在新实现下可能因代码指纹不同而拒绝恢复，这是预期保护。旧日志与权重未修改；要恢复旧实验须使用对应原代码版本，不能删除指纹检查强行续跑。旧CIFAR-100教师来源加载的默认接口仍保留，但继续训练必须遵守恢复校验。

## 先运行不下载的验证

```sh
conda activate ece661-kd
python -m scripts.check_environment
python -m pytest -q tests/test_cifar10_pipeline.py
python -m scripts.smoke_cifar10_models --device mps
```

pipeline测试使用构造图片和真实ResNet，覆盖CPU及可用时的MPS：教师CE→学生CE→学生KD、状态/来源检查、学生相同初始化、恢复后下一轮与连续CPU训练一致。MPS不声称逐位重放。无MPS时跳过对应设备测试，CPU测试仍必须通过。

## 真实数据短程运行（下一步，可由用户执行）

下面命令会实际下载/读取CIFAR-10。2026-10-29已通过有界检查脚本完成真实图片pilot：`ce_pilot.yaml` 仅一轮、2个训练batch和2个验证batch、batch=4；不是完整数据训练或正式准确率比较：
```sh
python -m scripts.run_cifar10 --config configs/cifar10/ce_pilot.yaml --role teacher --download
python -m scripts.run_cifar10 --config configs/cifar10/ce_pilot.yaml --role student
```

第一次打印的输出目录包含best.pt、last.pt、teacher_manifest.json等。验证pilot KD时，不改Git中的配置模板：
```sh
cp configs/cifar10/kd_pilot.yaml outputs/kd_pilot.local.yaml
```
编辑该本地YAML的teacher_checkpoint为教师manifest中的checkpoint_path，teacher_manifest为该教师输出目录下teacher_manifest.json的实际路径，然后执行：
```sh
python -m scripts.run_cifar10 --config outputs/kd_pilot.local.yaml --role student
```

调试教师只能在显式allow_unvalidated_teacher=true的非正式运行中使用；baseline拒绝它。若需MPS，将本地配置的device改为mps，教师和学生的dataset.preprocessing保持一致。

`mean/std=0.5`、validation_fraction=0.1、seed=42、lr=0.01、T=4、KD权重等全部是明确的接线调试值，不是团队确认的正式设置。正式配置在example.yaml中保持provisional/null，确认前不启动baseline。

## 运行产物与还未完成的工作

每个运行使用独立outputs目录，保存config、metadata、依赖、split、逐轮指标、best/last和教师来源。pilot只评估少量验证batch，summary不能作为全验证集准确率。checkpoint恢复支持development/baseline的epoch边界，pilot不允许恢复。

后续仍需：确定CIFAR-10正式预处理与超参数；真实数据短程检查与速度测量；训练合格的ResNet20教师；配对多seed的ResNet56 CE/KD；最后按协议使用测试集。此阶段没有接入CIFAR-10 DKD或reduced-data。

## 本次验证记录

接入前144项测试通过；新增17项CIFAR-10检查后，全仓库161项通过（含本机MPS路径）。依赖检查、原有smoke、MPS模型smoke、文档链接与忽略规则均通过。结构化记录见 [验证摘要](../results/cifar10_pipeline_checks_20261029.json)。

## 真实图片检查（2026-10-29）

可重复执行有界控制脚本，数据已下载时不需要 --download：
```sh
python -m scripts.check_cifar10_real_data
```
首次使用且本地无数据时，显式加 `--download`。脚本固定使用batch=4、2个训练/验证batch，运行CPU教师CE、CPU/MPS学生CE与KD；另用每类2张真实训练图片检查CPU下一轮恢复，不打开测试集做评估。

本次官方压缩包MD5匹配；CE/KD损失有限、教师文件未改变、正式入口拒绝pilot教师。20图CPU恢复的模型/BN、optimizer、scheduler、loader generator和RNG逐项一致；第二轮loss在连续/恢复两种情况下都为2.8759479999542235。该数值只证明恢复，不代表收敛。

原始config/权重/日志/report在忽略的outputs目录内；小型 [真实pilot验证摘要](../results/cifar10_real_pilot_checks_20261029.json) 可用于review。学生验证CE约20，且只看8张图片，不是可用基线或正式结果；小batch的启动/编译开销也使此次耗时不能用于估算完整epoch速度。

下一步仍需确认正式协议、做有代表性的更长开发运行和速度测量、训练合格教师、设计CIFAR-100分量消融。本次检查不意味着整周任务和正式研究已全部完成。
