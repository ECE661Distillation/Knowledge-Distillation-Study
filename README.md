# ECE 661 — Knowledge Distillation Study

成员：ke（Ke Ning）、zhonghan（Zhonghan Dai）、yanpei（Yanpei Yu）。研究包括 MNIST 经典 KD、CIFAR-10 reverse KD、CIFAR-100 KD/DKD 消融和减少学生训练数据的扩展实验。

## 队友现在需要做什么

依次完成：**获取最新 main → 创建 Conda 环境 → 验证 → 创建自己的任务分支 → 开始开发**。环境配置已通过 PR #2 合并；本 README 更新合并后即可按下面步骤操作。

### 1. 获取项目

第一次使用，在你自己的项目目录中运行：
```sh
git clone https://github.com/ECE661Distillation/Knowledge-Distillation-Study.git
cd Knowledge-Distillation-Study
```
已经 clone 的成员先进入自己的仓库目录，然后运行：
```sh
git status
git switch main
git pull --ff-only origin main
```
先保存当前修改再切分支。`origin` 是 GitHub 仓库的默认远程名称；`pull --ff-only` 获取远程更新，只在本地可以直接向前更新时应用，不会自动创建合并提交。如果停止并提示分支分叉，先联系队友检查，不要强制覆盖。

### 2. 创建并验证 Conda 环境

当前统一配置适用于 **Apple Silicon（M 系列）、macOS 14+**。Intel Mac 请先沟通兼容版本。提前安装 Conda/Miniforge，在仓库根目录运行：
```sh
conda env create -f environment.yml
conda activate ece661-kd
```
环境只需创建一次；已创建 `ece661-kd` 的成员只执行 activate。不要同时激活旧 `.venv`。Python 3.11.15、pip 和项目依赖均已指定版本；[环境维护说明](docs/environment.md) 包含升级流程和 Apple Silicon 构建清单。

每个人都执行以下四项验证：
```sh
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```
预期：版本一致、无依赖冲突、`3 passed`，最后输出 loss/accuracy。Smoke test 使用合成 CPU 数据，验证训练、评估和检查点保存/加载，不下载数据集。将芯片、macOS、Python/PyTorch 版本和验证结果发到团队现有沟通渠道；报错时附上原始错误。ke 本机已通过，其他成员需自行验证。

### 3. 配置 VS Code

推荐安装 [Git Graph（作者 mhutchie）](https://marketplace.visualstudio.com/items?itemName=mhutchie.git-graph)，扩展 ID 为 `mhutchie.git-graph`。在 VS Code 扩展面板搜索并安装；已配置 `code` 命令时也可以运行：
```sh
code --install-extension mhutchie.git-graph
```
用 VS Code 打开仓库，通过命令面板搜索 `Git Graph: View Git Graph`，查看本地/远程分支、提交历史和文件差异。Fetch 后查看远程进度；提交前查看 diff。Git Graph 是辅助工具，本文的 Git 命令仍然适用。

为运行 Python 安装 Microsoft 的 Python 扩展，通过 `Python: Select Interpreter` 选择 `ece661-kd` 中的 Python。

### 4. 从最新 main 创建自己的分支

命名统一为 **`name-content`**：名字使用 `ke`、`zhonghan`、`yanpei`，内容使用简短英文和连字符。以下分支是任务示例，不是已创建的公共实验分支。先更新 main，再只执行属于自己的那一条：
```sh
git switch main
git pull --ff-only origin main
```

| 成员 | 创建分支的命令 | 第一批任务与主要范围 |
| --- | --- | --- |
| ke | `git switch -c ke-cifar-resnet` | CIFAR 共享 ResNet：`src/models/resnet.py`；随后做 CIFAR-10 reverse KD |
| zhonghan | `git switch -c zhonghan-cifar-data` | CIFAR 数据加载、固定划分和子集：`src/data/cifar.py`；随后做 CIFAR-100 基线 |
| yanpei | `git switch -c yanpei-mnist-baseline` | MNIST 数据、MLP 监督基线：`src/data/mnist.py`、`src/models/mlp.py`、`configs/mnist/`、`experiments/mnist/` |

分支继承创建时的 main。先在本地检查 `git branch --show-current`，确认位于自己的分支再改代码。`src/train.py`、`src/evaluate.py`、`src/utils.py` 和共享 loss 接口暂由 ke 主改、zhonghan review；跨范围修改先协调。CIFAR-100/DKD 仍由 ke 和 zhonghan 共同负责。

### 5. 开发、提交和交付

每项任务使用一个短期分支。先查看和测试，再提交指定文件；下面的 `<file>` 和 `<your-branch>` 必须换成真实路径和分支名：
```sh
git status
git diff
python -m pytest -q
git add <file>
git commit -m "Describe this change"
git push -u origin <your-branch>
```
`commit` 保存本地快照，`push` 上传到 GitHub。**不需要每个 commit 或每次小文档调整都开 PR**，可在同一分支累计相关修改；功能或一批连贯修改完成后再开一个 PR，写明内容和验证结果，至少一名队友 review 后合并。不要直接向 main 推实验代码。

共享模块合并后，其他成员先提交自己的修改，再在自己的分支更新：
```sh
git fetch origin
git merge origin/main
```
这会把最新 main 合入当前任务分支。冲突时与相关负责人核对；不要盲目接受一侧，也不要 force-push。详见 [Git 教程](docs/git_workflow.md)、[贡献规范](CONTRIBUTING.md) 和 [AI 规则](AGENTS.md)。

## 正式实验前的共同约定

先跑通监督基线，再加入 KD、DKD 消融，最后做 50% 学生数据扩展。开始正式训练前，在配置和 [实验协议](docs/experiment_protocol.md) 中确认：

- 验证集比例、划分/训练种子、增强和指标；共享划分/子集索引及校验值，测试集不参与选参。
- CIFAR ResNet 的具体结构；KD/DKD 的 KL 方向、归约、温度平方缩放和权重含义。教师使用 eval/no-grad，先验证损失测试。
- 数据、模型、教师和损失接口；匹配学生训练预算，记录检查点来源、实际配置、seed、版本和指标。
- 50% 学生数据从固定训练部分中选取，教师仍用完整训练部分；模板里的 `null` 参数尚未确定。

## 当前代码与目录

- `src/`：共享 MLP、监督训练/评估、配置与检查点工具；`data/`、`losses/` 预留待实现。
- `configs/`：可运行的 smoke 配置及待填写的研究配置。
- `experiments/`：MNIST、reverse KD、DKD、reduced data 的组织与分析位置。
- `scripts/`、`tests/`：环境验证、快速 smoke 和单元测试。
- `docs/`：[架构](docs/architecture.md)、[实验协议](docs/experiment_protocol.md)、[Git 教程](docs/git_workflow.md)、[环境维护](docs/environment.md)。
- `data/`、`checkpoints/`、`outputs/`：被 Git 忽略的本地文件；`results/` 只提交小型、review 过的结果摘要。

当前仅实现合成数据监督训练。真实数据流水线、CIFAR ResNet、KD/DKD、教师接入、研究配置校验和可恢复训练检查点尚未实现；目前检查点只保存模型和配置。CPU 默认可用，MPS 可选；Linux/CUDA 尚未验证。不要提交数据集、大型检查点、密钥或生成日志。

## GitHub 检查记录（2026-10-26）

三名成员账号均有访问权限；这不能代替各自机器的 clone/运行验证。Actions 功能已开启，但工作流数量为 0，**尚无自动 CI**。现有凭据缺少 workflow scope，工作流模板保存在 `docs/github-actions-tests.yml.example`，需有权限的成员之后启用。分支保护/ruleset 接口返回套餐限制 403，当前依靠人工 PR review 和本地测试。

本机依赖检查、3 项 pytest 和 CPU smoke 已通过。以 GitHub 当前页面为准查看 PR 状态。

课程原始 proposal/PDF 在搭建时未能读取，范围来自团队提供的说明。说明中的 poster 日期为 2026-12-09，报告截止为 2026-12-11，请以课程最新通知确认。
