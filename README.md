# ECE 661 — Knowledge Distillation Study

Team: Ke Ning, Zhonghan Dai (DZH), Yanpei Yu (YYP).
Study classical KD and DKD through MNIST, reverse KD on CIFAR-10, component ablations on CIFAR-100, and reduced student data.

## Quick start (Apple Silicon Mac, macOS 14+)
The team uses Conda environment `ece661-kd`. Install Conda/Miniforge first if needed. From the repository root:
```sh
conda env create -f environment.yml
conda activate ece661-kd
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```
Python 3.11.15 and pip are pinned in `environment.yml`; all Python package versions, including transitive dependencies, are pinned in `requirements.txt`. See [environment maintenance](docs/environment.md) for updates and platform limits. Do not activate the old `.venv` at the same time.

The smoke test uses synthetic CPU data, performs training/evaluation and a temporary checkpoint round trip, and downloads nothing. Run commands from the repository root. CPU is supported; MPS is optional.

## 开始各自分支前（团队必读）

1. 每位成员先完成上面的 Conda 安装和四条验证命令，在环境 PR 中记录芯片、macOS、Python/PyTorch 版本以及测试结果。当前只有 Ke 的 Apple Silicon 环境验证完成；其他成员请自行验证，不要把 MPS 可用等同于完整实验已验证。
2. 一位队友 review [环境 PR #2](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/2)，确认自己的环境能运行。合并后，所有人从最新 `main` 建立独立分支。还在使用旧 `.venv` 的成员切换到 Conda。
3. 按下表拆分第一批工作。共享文件由一人主改、另一人 review；如需跨范围修改，先在 PR 中说明并与负责人协调。

| 成员 | 第一批任务 | 主要文件范围 |
| --- | --- | --- |
| YYP | MNIST 数据加载、教师/学生 MLP、监督基线 | `src/data/mnist.py`、`src/models/mlp.py`、`configs/mnist/`、`experiments/mnist/` |
| Ke | 共享 CIFAR ResNet 模型，供 CIFAR-10/100 复用；随后做 reverse KD | `src/models/resnet.py`、`configs/cifar10/`、`experiments/reverse_kd/` |
| DZH | CIFAR-10/100 数据加载、固定划分、子集索引；随后做 CIFAR-100 基线 | `src/data/cifar.py`、`configs/cifar100/`、`experiments/dkd/` |
| Ke 主改、DZH review | 共享训练器、KD/DKD 接口、检查点和配置校验 | `src/train.py`、`src/evaluate.py`、`src/utils.py`、`src/losses/` |

上表是初始协调分工；CIFAR-100 配置与 DKD 实验仍由 Ke 和 DZH 共同协商。共享模块实现后先合并，再让实验分支同步，避免复制训练循环。每个功能 PR 应包含对应测试；先跑通监督基线，再加 KD，之后做 DKD 消融，最后做 50% 数据扩展。

分支统一命名为 `Name-content`（使用连字符），例如 `Ke-cifar-resnet`、`DZH-cifar-data`、`YYP-mnist-baseline`。每项任务建一个短期分支。

### 开分支与同步

先保存当前工作；不要用下面的流程丢弃本地修改。在环境 PR 合并后运行：
```sh
git switch main
git pull --ff-only origin main
git switch -c YYP-mnist-baseline
# Ke 可使用 Ke-cifar-resnet；DZH 可使用 DZH-cifar-data
```
已有实验分支需要接收共享模块更新时，先提交自己的修改，再执行：
```sh
git fetch origin
git switch <your-feature-branch>
git merge origin/main
```
PR 应写明修改内容、实际执行的测试、共享接口或实验协议变化；至少一位队友 review。不要直接向 `main` 推实验代码。详细恢复和冲突处理见 [Git tutorial](docs/git_workflow.md)。

### 正式训练前必须确认

- **数据协议**：每个数据集的验证集比例、划分种子、训练种子、增强方式和指标。保存可复用的划分/子集索引及校验值；所有方法使用相同划分。测试集不参与选参。
- **模型与损失协议**：具体 CIFAR ResNet 结构；KD/DKD 的 KL 方向、归约、温度平方缩放和各权重定义。教师使用 eval/no-grad；先写损失测试，再接入实验。
- **共享接口**：先确定数据加载、教师输入和损失调用方式。当前 `train_epoch` 仅支持监督训练，`load_config` 仅检查 YAML 映射，检查点仅保存模型和配置；教师训练支持、研究配置校验、优化器/调度器/RNG 恢复仍待实现。
- **实验记录**：约定训练预算与教师检查点来源，保存实际配置、版本、seed、划分校验值和指标。50% 学生子集从训练部分中选取，教师保留完整训练部分。模板中的 `null` 不代表已批准参数。

这些决定在首次真实训练的 PR 中落实到配置和 [experiment protocol](docs/experiment_protocol.md)。当前不替团队填写尚未确定的研究超参数。

### GitHub 实测状态（2026-10-26）

- 已直接连接并检查仓库；`Eva-Ning-git`、`longsail313`、`Yolanda-Yyp` 均有 admin 权限，无待接受的仓库邀请。这证明仓库授权，不能证明队友电脑上的登录/clone 已成功。
- Actions 功能开启，但当前工作流数量为 **0**，因此没有自动 CI 测试。当前登录凭据缺少 `workflow` scope；CI 模板见下方说明，尚未启用。
- 分支保护和 ruleset 接口均返回套餐限制 **403**；不能宣称已有受保护的 `main`。暂按人工 PR review 流程协作。
- 检查时环境 PR #2 开放且可合并，没有 review，也没有 CI 检查结果。该记录是一次快照；之后以 GitHub 页面为准。
- 本机 Conda 环境版本一致，依赖检查、3 项 pytest 和 CPU smoke test 已通过。队友环境及 Linux/CUDA 尚未验证。

## Layout and status
- `src/`: shared MLP, training, evaluation, configuration and checkpoint utilities; `data/` and `losses/` are future implementations.
- `configs/`: working synthetic smoke config and provisional research templates.
- `experiments/`: MNIST (YYP), reverse KD (Ke), DKD (Ke + DZH), reduced data (team).
- `scripts/`, `tests/`: verification and fast tests.
- `docs/`: [architecture](docs/architecture.md), [protocol](docs/experiment_protocol.md), [Git tutorial](docs/git_workflow.md).
- `data/`, `checkpoints/`, `outputs/`: ignored local artifacts. `results/`: small reviewed summaries only.

Only synthetic supervised training is implemented. Research configs are design templates, not executable pipelines; ResNets, dataset loaders, KD/DKD, schedules and full experiment runners remain to implement. MLP defaults are examples, not agreed research architecture.

See [CONTRIBUTING.md](CONTRIBUTING.md) before changing shared code. CPU is the default; `choose_device("auto")` can select CUDA/MPS. Real runners must move both model and batches to the selected device and verify operation compatibility. MPS is optional, never required.

Proposal and instructor PDFs were unavailable during setup; project scope comes from the supplied setup brief. Dates from that brief: poster December 9, 2026; report December 11, 2026; verify against course announcements.

CI activation pending: the current GitHub OAuth credential lacks workflow scope. The workflow is preserved at docs/github-actions-tests.yml.example. With an authorized credential, copy it to .github/workflows/tests.yml and commit it in a PR; until then tests must be run locally.
