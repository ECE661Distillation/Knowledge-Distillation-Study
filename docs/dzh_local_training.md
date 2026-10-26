# DZH：Cursor 本地运行方案

后续更新：下面的一轮开发检查已完成。新的三轮趋势检查、蒸馏入口和云端算力前检查见 [compute_preflight.md](compute_preflight.md)；团队 Python 3.11.15 环境也已通过补验，见[实际记录](compute_preflight_status.md)。本文件保留 Cursor 打开和首次运行的方法，当前运行使用团队 Conda 环境。

选择：直接用 Cursor 打开本机已有仓库，先运行学生网络的 1 个完整训练轮次；检查后再安排 240 轮正式学生基线，随后训练共享教师。学生单次完整基线的当前粗估耗时约 3.9 小时，教师约 15.3 小时；先用学生检查流程能减少排错成本。

首次一轮检查的验证准确率为 12.66%，模型和日志已保存在本地；它仍属于开发检查。

## 1. 在 Cursor 打开现有仓库

Cursor 选择 File → Open Folder，打开：

```text
/Users/zhonghandai/.codex/.chatgpt-projects/g-p-6a8e4b2aec088191a7e9cd537940ffb9/Knowledge-Distillation-Study
```

Mac 的文件选择窗口可以用 Command+Shift+G 粘贴这个完整路径。Cursor 支持打开已有本地目录，见 [Cursor 官方说明](https://prod.cursor.com/help/getting-started/first-project)。

这个本地仓库现在使用 zhonghan-dev 长期开发分支，保留新增模型、训练入口和已下载的数据。与团队最新分支规范一致，不再继续使用原 feat/cifar100-week1 分支名。

Cursor 和 Codex 使用同一个文件夹。可以在 Cursor 看代码、运行命令；请让一个 AI 工具负责同一项代码修改，并在另一工具修改前检查 git status。训练开始后，保持本轮代码和配置固定。根目录 AGENTS.md 与 CONTRIBUTING.md 的协作规则继续适用。

## 2. 先运行一轮完整的学生开发检查

在 Cursor 的终端执行：

```sh
cd '/Users/zhonghandai/.codex/.chatgpt-projects/g-p-6a8e4b2aec088191a7e9cd537940ffb9/Knowledge-Distillation-Study'
conda activate ece661-kd
python -m scripts.check_environment
git branch --show-current
git status --short
python -m scripts.run_cifar100 --config configs/cifar100/student_local_check.yaml --role student
```

预期分支为 zhonghan-dev，开始前工作目录应干净。本机环境与数据已经准备好，因此这条命令不需要再次安装依赖或下载数据。在 Cursor 的 Python: Select Interpreter 中选择 ece661-kd；旧 .venv 保留用于历史结果，不作为当前默认环境。MPS 为显式选择；其他机器若没有 MPS，可复制此开发配置后明确改为 cpu，而不是静默回退。

本轮训练 ResNet-8x4，使用真实标签与 CE，不需要教师。拟定划分为原始训练集中的 45,000 张训练、5,000 张验证；全部样本各经过一次，验证不做随机增强，测试集不参与。批大小 64，训练与划分种子均为 42。该划分与此前试跑的 manifest hash 一致。

输出仍标记 PILOT ONLY，因为它是开发检查。通过有界的 704 个训练批次、79 个验证批次覆盖该划分的一个完整轮次；这与早先仅 3 个批次的 smoke pilot 不同。它不是最终基线，不能用于宣称蒸馏效果，也不支持把这个 pilot 直接续训为正式基线。

## 3. 查看什么

命令结束时会打印新输出目录，位于 outputs/cifar100-student-ce-pilot-s42-<时间>/。用 Cursor 打开该目录中的：

- metrics.jsonl：这一轮的训练损失、验证准确率、实际训练和验证样本数。应分别为 45,000 和 5,000。
- metadata.json：确认 device 为 mps、git_status 为空、代码提交及数据划分哈希已记录。
- config.yaml：本轮实际使用的配置快照。
- best.pt、last.pt：模型与训练状态文件；无需用文本编辑器打开。

这一步只产生一个轮次的指标点，还不是完整学习曲线。正式多轮运行会逐轮向 metrics.jsonl 追加数据；自动绘图尚未实现。

## 4. 我选择的正式学生基线建议

以下是明确建议，尚未代替与 Ke 的共同配置约定。先将它与 Ke 的消融流程统一，再在 baseline_reference.yaml 中填入空字段并设置 status: agreed，最后启动完整运行。

| 项目 | 建议 |
| --- | --- |
| 学生 | CIFAR ResNet-8x4 |
| 目标 | 仅交叉熵 CE，先建立参照结果 |
| 数据 | CIFAR-100 原始训练集按类别分层划分为 90%/10% |
| 划分种子 / 首跑训练种子 | 42 / 42；后续重复实验的种子集合共同确定 |
| 批大小 / 训练轮数 | 64 / 240 |
| 优化器 | SGD，学习率 0.05，momentum 0.9，weight decay 0.0005 |
| 学习率计划 | 在第 150、180、210 轮后分别乘 0.1；所有学生方法保持一致 |
| 设备 | 本机 MPS；长时间算力安排结合实际速度确定 |

SGD 日程来自仓库已记录的 MDistiller 配对参考配置；拟定验证划分属于本项目的协议差异。正式运行命令（在上述设置共同确定后）：

```sh
python -m scripts.run_cifar100 --config configs/cifar100/baseline_reference.yaml --role student
```

完整运行会从头训练，保留每轮 last.pt 并可按相同配置断点恢复。粗估 3.9 小时未计入所有验证、保存开销和持续温升；不要把它当作完成时间保证。完整教师训练与此阶段学生 CE 可以独立进行，推荐本机串行安排。

## 5. 训练后同步到 GitHub

使用同一个本地分支完成 commit → push → PR，再让队友审阅。可先在本地训练，推送依然需要该仓库的 Write 权限。共享源文件和小型结果摘要；data、outputs、checkpoints 和 .venv 已被忽略，权重通过团队约定的外部位置共享。

无需通过复制整个文件夹、另建远程仓库或上传数据集来同步。当前共享训练代码的后续改进见 compute_preflight.md 与 Git 提交记录。
