# ECE 661 — Knowledge Distillation Study

研究：MNIST 经典 KD、CIFAR-10 reverse KD、CIFAR-100 KD/DKD 与可选的减少学生数据实验。

## 快速开始

团队环境：Apple Silicon、macOS 14+、Python 3.11.15。Intel Mac 或 Linux/CUDA 的兼容配置须另行验证，见[环境说明](docs/environment.md)。

```sh
git clone https://github.com/ECE661Distillation/Knowledge-Distillation-Study.git
cd Knowledge-Distillation-Study
conda env create -f environment.yml
conda activate ece661-kd
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```

已建环境只需 activate。Smoke 使用合成 CPU 数据，不下载数据集。VS Code/Cursor 选择 ece661-kd 解释器。

## 协作

| 成员 | 长期分支 | 主要范围 |
| --- | --- | --- |
| Ke Ning（NK） | ke-dev | CIFAR-10 reverse KD、CIFAR-100 分量消融 |
| Zhonghan Dai（DZH） | zhonghan-dev | CIFAR-100 教师/学生基线、KD、完整 DKD、教师共享 |
| Yanpei Yu（YYP） | yanpei-dev | MNIST、可选扩展与结果整理 |

从最新 main 开发；相关修改集中在个人分支，以阶段性 PR 交付，至少一名队友 review。使用 merge commit，保留长期分支。命令与冲突处理见[Git 教程](docs/git_workflow.md)；共享模块边界和 AI 修改规则见 [CONTRIBUTING.md](CONTRIBUTING.md) / [AGENTS.md](AGENTS.md)。

## Project Roadmap & Responsibilities

**Project:** Understanding Knowledge Transfer in Classical and Decoupled Knowledge Distillation

**Course:** ECE 661, Fall 2026

**Team:** Ke Ning (NK), Zhonghan Dai (DZH), Yanpei Yu (YYP)

### 1. Project Scope

We investigate when and why Knowledge Distillation (KD) improves student learning through three required studies:

| Study | Models | Main Research Question |
|---|---|---|
| MNIST — Classical KD | Teacher: MLP-1200×2; Student: MLP-300×2 | How do temperature and missing-class transfer data affect distillation? |
| CIFAR-10 — Reverse KD | Teacher: ResNet-20; Student: ResNet-56 | Can a smaller teacher improve a larger student? |
| CIFAR-100 — KD/DKD | Teacher: ResNet-32×4; Student: ResNet-8×4 | What are the contributions of TCKD and NCKD, and does full DKD outperform classical KD? |

**Required CIFAR-100 conditions:** CE baseline, Classical KD, TCKD-only, NCKD-only, and Full DKD. All component-ablation conditions retain supervised CE.

**Optional extension:** Compare CE, KD, and DKD with 50% versus 100% student training data on CIFAR-100, subject to the remaining compute budget.

### 2. Team Responsibilities

| Member | Primary Ownership | Expected Deliverables |
|---|---|---|
| **Yanpei Yu (YYP)** | MNIST experiments | Teacher/student CE baselines; classical KD; temperature sweep (T = 1, 4, 8, 20); missing-class transfer experiment; per-class analysis and figures |
| **Ke Ning (NK)** | CIFAR-10 reverse KD; CIFAR-100 component ablations | ResNet-20/56 training and comparison; TCKD-only and NCKD-only configurations; loss verification; ablation analysis |
| **Zhonghan Dai (DZH)** | CIFAR-100 main experiments and shared teacher | ResNet-32×4 teacher; ResNet-8×4 CE baseline; Classical KD; Full DKD; checkpoint validation and sharing; central repeated comparisons |

**Optional extension ownership:**

- YYP: Coordinate reduced-data runs and results.
- NK: Prepare CE/KD reduced-data configurations.
- DZH: Prepare DKD reduced-data configurations.

**Shared responsibilities:** Code review, experiment reproducibility, debugging, statistical interpretation, report writing, poster preparation, and individual Q&A.

### 3. Timeline and Milestones

The schedule below accelerates the original proposal to reserve more time for analysis and final deliverables.

| Period | Main Objective | Expected Milestones |
|---|---|---|
| **Oct 27 – Nov 2** | Week 1 — Infrastructure and pilot validation | Shared training pipeline, initial models, data splits, KD/DKD loss tests, runtime profiling |
| **Nov 3 – Nov 9** | Week 2 — Integration and early formal experiments | Merge outstanding code; jointly finalize configurations; complete integration tests; start long-running teacher/baseline jobs; advance MNIST and CIFAR-10 studies |
| **Nov 10 – Nov 16** | Week 3 — Complete first-pass required experiments | First complete results for MNIST temperature/missing-class, CIFAR-10 reverse KD, and all five CIFAR-100 student conditions |
| **Nov 17 – Nov 23** | Week 4 — Repetitions and verification | Target three seeds for CIFAR-100 CE/KD/DKD; analyze variability and discrepancies; optional reduced-data experiments if feasible |
| **Nov 24 – Nov 30** | Week 5 — Analysis and drafting | Final result tables and figures; reproducibility review; complete report and poster drafts |
| **Dec 1 – Dec 8** | Final preparation | Finalize poster/report, rehearse presentation, prepare individual Q&A |
| **Dec 9** | Poster presentation | In-person presentation, 1:00–4:00 PM |

**Internal targets:** All required experiment types should have first-pass results by November 16, and central repeated experiments should be completed by November 23 when compute resources permit. These are team planning targets, not additional course deadlines.

### 4. Near-Term Action Items (November 5–9)

**YYP — MNIST**

- [x] Address PR #5 review feedback and integrate with shared KD utilities (completed and merged via PR #6).
- [ ] Complete the temperature-sweep implementation and initial comparisons.
- [ ] Implement missing-digit transfer with an equivalent restricted-data CE baseline.
- [ ] Prepare overall accuracy, omitted-class accuracy, and confusion-matrix outputs.

**NK — CIFAR-10 and CIFAR-100 Ablations**

- [ ] Validate the CIFAR-10 ResNet-20/56 pipeline and training configurations.
- [ ] Run representative development checks and profile training time.
- [ ] Prepare Teacher CE, Student CE, and Student KD formal configurations.
- [ ] Verify TCKD/NCKD loss decomposition against the shared implementation.
- [ ] Prepare TCKD-only and NCKD-only configurations using the common CIFAR-100 protocol.

**DZH — CIFAR-100**

- [ ] Finalize the common CIFAR-100 training protocol with the team.
- [ ] Confirm hardware availability and training-time estimates.
- [ ] Start the full Teacher CE and independent Student CE baseline when approved.
- [ ] Prepare Classical KD and Full DKD runs using the verified teacher checkpoint.
- [ ] Establish the teacher-checkpoint sharing and verification procedure.

**Whole Team**

- [ ] Review all final experiment configurations together before formal training.
- [ ] Run the full test suite after integrating shared-code changes.
- [ ] Agree on training seeds, model-selection rules, and result format.
- [ ] Confirm compute resources and job scheduling.
- [ ] Review progress twice per week.

### 5. Experiment Completion Criteria

An experiment is considered complete when:

- [ ] The configuration and research status are approved before the formal run.
- [ ] The model has completed the agreed training schedule.
- [ ] The validation results and best checkpoint are available and verified.
- [ ] The run records its seed, data split, model, loss weights, code version, and training environment.
- [ ] Parameters, inference FLOPs, accuracy, and relevant training curves are recorded.
- [ ] Results are added to a reviewed summary and interpreted against the appropriate baseline.

Within controlled comparisons, student models should use matched architectures, splits, augmentations, optimization settings, and training budgets. Teachers remain frozen during KD.

The official test sets must not be used for hyperparameter selection. Pilot runs are kept separate from formal results.

For central CIFAR-100 CE/KD/DKD comparisons, the target is three independent student training seeds, reporting individual accuracies and mean ± standard deviation.

### 6. Experiment Priority

When time or GPU resources are limited, prioritize in this order:

1. **Required experiments:** Complete every mandatory MNIST, CIFAR-10, and CIFAR-100 comparison.
2. **Reliability:** Verify important results, repeat central comparisons, and investigate discrepancies.
3. **Optional extension:** Evaluate reduced student data only when required experiments are secure.
4. **Presentation quality:** Reserve sufficient time for figures, interpretation, report writing, poster design, and Q&A.

Do not sacrifice required experiments or reproducibility to expand optional work.

### 7. Collaboration and Review

- Develop on personal branches and keep `main` stable.
- Use shared data, model, training, evaluation, and loss implementations wherever possible.
- Submit focused PRs with a concise change summary and test evidence.
- Require at least one teammate review before merging.
- After a PR is merged, synchronize `main` into active branches and rerun relevant tests.
- Store large datasets, weights, and raw logs outside Git; commit only small validated summaries and necessary documentation.
- Do not reuse discarded or incomplete teacher runs as formal checkpoints.
- Rebalance repeated training jobs and debugging responsibilities according to actual workload and compute availability.

### 8. Final Deliverables

- Reproducible project repository with experiment configurations and relevant source code.
- Results and analysis for all required experiments.
- Poster in PDF format using the course template.
- Final written report in PDF format, no more than six pages excluding references.
- In-person poster presentation on **December 9, 2026**.
- Individual preparation to explain the full project and answer technical questions.

All members contribute to the report and poster. The exact final-report submission deadline should be checked on Canvas.

## Git Quick Reference — Git 速查

以下以 `ke-dev` 为例；其他成员替换为 `zhonghan-dev` 或 `yanpei-dev`。在项目根目录执行。合并或重置前先检查状态；有未提交修改时，先保存并提交需要保留的工作。

### 1. Check Status — 查看当前状态

```bash
git status
git branch -vv
```

### 2. Fetch & Update — 获取最新 main 并同步到个人分支

适用于队友的 PR 已经合并，需要更新自己的代码。`fetch` 获取远程记录；后面的 `merge` 才把更新整合到当前分支。

```bash
git fetch origin
git switch main
git merge --ff-only origin/main

git switch ke-dev
git merge main
```

`--ff-only` 只允许本地 main 沿远程历史向前更新；如果失败，先检查分叉原因。个人分支合并发生冲突时，按 [Git 教程](docs/git_workflow.md) 处理，检查结果并运行相关测试，再 push。

### 3. Commit & Push — 提交代码 / 更新已有 PR

```bash
git switch ke-dev
git diff
git add README.md
git diff --cached
git commit -m "Update Git quick reference"
git push origin ke-dev
```

这里以只修改 README 为例；其他修改把 `README.md` 换成实际需要提交的文件。确认所有改动都需要提交时，也可以使用 `git add .`。首次 push 可使用 `git push -u origin ke-dev`。如果已有该分支到 main 的 Open PR，push 后会自动更新，不需要重新创建 PR。

### 4. Create PR & Merge — 创建并合并 PR

先完成上面的 commit 和 push，然后在 GitHub 上：

1. **New pull request** → `base: main` ← `compare: ke-dev`（已有 Open PR 则使用原 PR）。
2. 填写修改说明和验证结果，提交 PR。
3. 至少一名队友 review，通过后选择 **Create a merge commit**，保留个人长期分支。

合并后，所有成员按第 2 节同步最新 main，再继续在自己的分支开发。只 push 到个人分支的修改不会自动进入其他队员的分支。

### 5. Reset — 放弃本地修改，使用远程版本

**谨慎使用：以下操作会丢弃该分支未提交的 tracked 文件修改，并把分支退回远程位置；远程没有的本地 commit 将不再由该分支保留。未跟踪文件通常仍会保留。需要的工作先备份。**

```bash
git fetch origin
git switch ke-dev
git reset --hard origin/ke-dev
```

如果只想撤销某个文件未暂存的修改（恢复到暂存区版本）：

```bash
git restore path/to/file
```

**Team Rules：** 在个人分支开发，通过 PR 合并到 main，合并后及时同步。合并或重置前检查 `git status`，不要强制推送共享分支。推荐安装 VS Code 的 [Git Graph](https://marketplace.visualstudio.com/items?itemName=mhutchie.git-graph) 查看提交关系；文件对比可在 Source Control 中点击改动文件。

## 代码与文档入口

- `src/`：共享模型、数据、损失、训练/评估及检查点工具；实验不复制训练循环。
- `configs/`：开发配置可执行；`*_reference.yaml` 是待填写/确认的研究模板，`baseline_candidate.yaml` 是待确认的具体提案，不会自动启动正式训练。
- `scripts/`、`tests/`：运行入口、环境检查、CPU 测试；`experiments/` 按实验组织工作。
- [MNIST](experiments/mnist/README.md)：模型、初步结果与运行入口。
- [CIFAR-10 reverse KD](experiments/reverse_kd/README.md)：ResNet-20/56、数据加载、共享 CE/KD 入口与运行方法。
- [CIFAR-100 协作与运行](docs/cifar100.md)：NK/DZH 只需从这里查看配置、目标定义、教师交接。
- [架构与接口](docs/architecture.md) · [实验协议](docs/experiment_protocol.md) · [环境维护](docs/environment.md)。

CIFAR-100 流水线支持 CE/KD/DKD 与分量消融。正式训练参数须由团队共同确认；baseline 配置为 provisional 时，入口拒绝启动。MNIST 已有初步运行，CIFAR-10 已有开发入口；两者完整研究比较、减少数据和最终测试集评估仍待完成。

2026-11-07：DZH 的 seed-42 CIFAR-100 教师/独立学生 CE 均已完成 240 轮，
最佳模型完整 5k 验证复算为 78.52% / 71.50%；见[小型结果汇总](results/cifar100_ce_validation_s42_20261107.csv)
与[来源及第二周审查项](docs/cifar100.md#第二周交付与待审查项2026-11-07)。

2026-11-16，使用已验收的 seed-42 教师，Classical KD 和 Full DKD 各在课程 TPU 上完成
240 轮，完整验证复算分别为 73.80% 和 75.40%。
[首轮对比、曲线与复现说明](docs/cifar100.md#首轮正式蒸馏-seed-42)。

2026-11-18，seed-42 Student CE 在同型号 TPU 上完成 240 轮复跑，最佳验证准确率为
72.12%。[复跑结果与五组对比](docs/cifar100.md#第四周-student-ce-tpu-复跑)。

`data/`、`checkpoints/`、`outputs/` 是被忽略的本地文件；`results/` 仅存实验汇总及必要来源说明，临时验证记录放 `outputs/`。不要提交数据集、权重、密钥或原始运行日志。CUDA 需目标机预检；实验性单芯片 TorchTPU 支持须按 [CIFAR-100 指南](docs/cifar100.md)完成独立环境、数值和断点检查；付费资源和实际权重外部上传均需确认。
