# 三人 setup 与首周执行方案

适用周期：2026-10-26 至 2026-11-01。ke 负责安排、集成和最终合并。以下为本轮明确分配的执行责任；不代表队友已领取或完成。本方案不替代正式研究超参数确认。

## 1. 本周目标与当前起点

本周完成一个可共同使用、可测试的开发底座，并跑通三个主实验的短程流程。先确保代码和数据权限正确，再投入完整训练；本周不承诺正式准确率或所有大模型训练完成。

2026-10-26 检查状态：
- main、远程 ke-dev、远程 yanpei-dev 均在 516da35，包含搭建、统一环境和长期分支说明。
- ke-dev 本地另有 reverse KD 方案提交；保留这些工作，不 reset。
- zhonghan-dev 的 1c19b8a 含 CIFAR-100、x4 ResNet、KD/DKD、恢复和测试；PR #4 仍开放，尚未进入 main。
- ke 已提供在统一环境运行 PR #4 的版本检查、pip check 和 72 项测试通过输出；最后一次 smoke 的完整退出结果仍需确认。zhonghan 的最新提交也记录了统一环境复验。尚未完成独立数学/代码 review，不能只凭测试数批准全部实现。
- yanpei 的远程分支存在；无法据此判断她的本地未推送工作或机器验证状态。

## 2. 每个人的主责任

| 成员 | 第一责任 | 本周交付 | 主要 reviewer |
| --- | --- | --- | --- |
| ke | 集成协调；CIFAR-10 reverse KD；CIFAR-100 分量消融设计 | ResNet20/56、CIFAR-10 数据与薄入口、CE/KD 短程验证、分量消融协议 | zhonghan review 模型/接入，yanpei 检查文档和运行说明 |
| zhonghan | 共享训练底座；CIFAR-100 基线/经典KD/完整DKD | 完成 PR #4 审阅整改；通用教师/划分接口；共享模块测试；CIFAR-100 试运行记录 | ke review 共享接口与科学定义 |
| yanpei | MNIST 教师/学生、经典KD和 missing-class | MLP/数据/薄入口、CE/KD 短程验证、温度与 missing-class 协议 | ke review 实验与数据边界，zhonghan review 共享接口使用 |

**单个共享文件同一阶段只有一个主改人**。其他人通过明确需求和 review 协作，不同时在自己的 dev 分支重写同一接口。角色是编辑协调，不限制阅读和提出问题。

## 3. 文件责任边界

### zhonghan 主改（先完成共享底座）

- `src/train.py`、`src/evaluate.py`、`src/utils.py`、`src/checkpoint.py`。
- `src/losses/`：唯一的 KD/DKD/分量目标实现及测试。ke 审核分解定义；yanpei 验证 MNIST 接入。
- `src/teacher.py`：泛化教师来源校验，保留 CIFAR-100 现有约束，增加显式 dataset/architecture/num_classes 支持；不移除保护来适配新实验。
- 新增通用划分工具（建议 `src/data/splits.py`）：统一 manifest 约定，但不擅自改变已有 CIFAR-100 索引、hash 或版本；兼容性修改要有测试。
- `src/models/resnet.py` 的 x4 实现、CIFAR-100 加载/入口/配置；共享 `__init__.py` 导出由 zhonghan 统一接入。

### ke 主改

- `src/models/cifar_resnet.py`：标准 CIFAR ResNet20/56；不修改 x4 模型。
- `src/data/cifar10.py`、`scripts/run_cifar10.py`、`configs/cifar10/`、`experiments/reverse_kd/`、相应新测试文件。
- CIFAR-100 TCKD/NCKD 的实验设计与结果分析。分量配置待 zhonghan 当前配置工作完成后由 ke 接手；接手前明确文件清单，不并行改同一 YAML。
- 团队 README、任务安排和集成说明。队友需改 README 时先把信息写进各自实验 README，ke 集中汇总。

### yanpei 主改

- `src/models/mlp.py`、`src/data/mnist.py`、`scripts/run_mnist.py`、`configs/mnist/`、`experiments/mnist/`、相应新测试文件。
- 修改 MLP 时保持现有默认构造和 smoke 调用兼容；教师/学生大小显式配置，不把 smoke 默认值当最终架构。
- missing-class 数据选择逻辑及测试；不把测试数据拿来做 transfer data。

### 暂时集中管理

- environment.yml、requirements.txt、locks/ 由 ke 维护；新增包先说明用途，相关人复验，不各自升级版本。
- 各人可添加独立测试文件；不要为了实验通过删旧测试或降低断言。
- 数据、checkpoint、原始日志只留被忽略目录；小型结果摘要按不同实验文件保存，不争改同一张汇总表。

## 4. setup 按这个顺序执行

### S1：三人确认本机环境（每人完成）

在自己的仓库根目录，若仍激活旧 .venv，先退出它；已有 Conda 环境不要重复创建。首次安装才执行 `conda env create -f environment.yml`。然后：
```sh
conda activate ece661-kd
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```
将芯片、macOS、Python/PyTorch、测试输出、smoke 退出结果记录到各自实验 README 的验证段或团队沟通渠道。分支不同会导致测试数量不同；main 原有 3 项、PR #4 当前 72 项，不要求所有阶段永远同一数量。依赖必须符合统一环境，MPS 是否可用单独记录。

### S2：ke 审阅 PR #4，zhonghan 修正

ke 检查：CIFAR 模型定义、验证划分、KD方向/T²/归约、DKD分量、teacher eval/no-grad、恢复字段和现有接口兼容性。先做独立数学/代码审阅，再判断测试覆盖是否充分。yanpei 同时读运行说明并尝试 smoke，指出初学者无法执行的步骤。

PR #4 只修正本阶段发现的问题；zhonghan 暂缓向同一个开放 PR 加入无关后续功能。ke 确认代码和测试后，通过 merge commit 合并并保留分支。本方案本身不授权自动合并。

### S3：接收共同底座（PR #4 合并后）

每人先提交自己已有修改，确认工作区干净；保留个人 dev 分支，不 reset：
```sh
# 先 git switch 到自己的分支：ke-dev / zhonghan-dev / yanpei-dev
git status
git fetch origin
git merge origin/main
python -m scripts.check_environment
python -m pytest -q
python -m scripts.smoke
git push
```
共同起点是“都包含同一份已审阅 main”，不是强迫大家的分支提交 hash 完全相同。个人已有文档或工作可以继续保留。各自记录 `git rev-parse origin/main` 作为本阶段共同基线；正式比较使用可追溯的运行 commit/配置。

### S4：zhonghan 泛化共享接口，ke/yanpei 并行做独立模块

zhonghan 在下一个共享底座阶段完成以下需求：
- 数据加载返回训练集、验证集和 manifest；dataset ID、索引来源、target order、split seed、比例与摘要明确。
- 教师加载接受明确的数据集/架构/类别数及构造器，检验来源、权重 hash、划分一致和角色，不从100类默认为10类。
- CE 与 KD 复用同一 batch loop；保留现有 `train_epoch` 监督调用兼容。
- CIFAR-100 原有行为保持兼容，增加 CIFAR-10/MNIST 接口测试；不要求为了抽象而重写所有脚本。

ke 提供 ResNet20 构造需求，yanpei 提供 MLP 构造需求与 checkpoint metadata；两人先做模型、数据和测试。共享接口阶段合并后再接入，不直接 merge 对方 dev 来长期维持依赖。

## 5. 统一接口的验收清单

| 接口 | 必须满足 |
| --- | --- |
| 模型 | 只输出原始 `[batch, classes]` logits；10类/100类明确；教师和学生可独立构造 |
| 数据 | batch 为 `(inputs, targets)`；验证无随机增强；训练/验证不重叠；保存/复验索引 manifest |
| KD目标 | 全仓库复用一份；CE/KD权重、温度和 warmup 显式；教师 logits 不反传 |
| 训练 | 调用方放置模型到 device；教师冻结且 eval；学生正常 train；loss/梯度有限 |
| 评估 | accuracy 统一用0到1，按样本数汇总；模型选择规则统一 |
| 恢复 | 模型、优化器、调度器、epoch、随机状态和数据 generator；元信息不匹配时拒绝 |
| 记录 | 运行commit、dirty状态、配置、环境、seed、split、教师hash、指标与设备可追溯 |

接口具体签名以审阅后 main 为准。当前 PR #4 的 `StudentObjective.begin_epoch`/supervised/distill 及 keyword-only teacher 可直接复用；不为每个实验复制损失类或训练循环。

## 6. 每日安排（10/26—11/01）

| 日期 | ke | zhonghan | yanpei | 当日验收 |
| --- | --- | --- | --- | --- |
| 周一 | 发放本方案；审阅PR4；完善reverse KD方案 | 处理PR4问题，交付接口需求回复 | 验证环境，写MNIST比较方案 | 责任明确，三人记录环境，PR4问题有清单 |
| 周二 | ResNet20/56及前向/反向测试 | 完成共享底座review整改；准备通用接口 | 教师/学生MLP及模型测试 | 模型输出/梯度正确，旧smoke不受影响 |
| 周三 | CIFAR-10划分/变换与测试 | teacher/manifest/通用split兼容实现与测试 | MNIST划分/变换与missing-class选择测试 | 训练验证无泄漏、索引可复用 |
| 周四 | 同步已合并底座，接CIFAR-10薄入口 | 合并接口阶段后支持接入；CIFAR-100配置校验 | 同步底座，接MNIST薄入口 | 三条路径均能运行合成/小批量检查 |
| 周五 | ResNet20/56短程CE及恢复检查 | CIFAR-100 CE和KD/DKD短程复验 | MNIST CE与KD短程检查 | 记录命令、耗时、状态恢复和教师冻结证据 |
| 周六 | reverse KD短程接线；设计TCKD/NCKD对比配置 | 复核分量协议、共享教师要求和训练预算 | 温度1/4/8/20与missing-class协议；小规模检查 | 配置可验证，调试与正式结果分开 |
| 周日 | 汇总瓶颈、阶段PR与下周安排 | 提交CIFAR-100阶段摘要 | 提交MNIST阶段摘要 | 每人一份可review阶段交付；不强求正式大训练完成 |

前置共享接口未完成时，入口接入顺延；继续独立模型/数据测试，不复制另一套共享实现来赶日程。若 Mac 上完整训练预算不可行，先记录实测每epoch时间、内存和预估总时长，再由团队决定后续计算资源，不默认租用或启动远程作业。

## 7. 正式运行前的参数决策

ke 汇总，数据集负责人填写提案并由 reviewer 确认；不要求 MNIST 与 CIFAR 使用相同数值超参数。每组受控比较内部必须匹配。

- 每个数据集：验证比例、split seed、配对训练seed、增强/归一化、batch、epoch、优化器、lr/schedule、模型选择规则。
- KD：温度、CE/KD权重的明确约定、warmup和选参预算；MNIST指定温度1/4/8/20作为研究因素，不自动沿用到CIFAR。
- CIFAR-100五组：CE、KD、CE+TCKD、CE+NCKD、CE+完整DKD；共用合格教师、学生初始化/种子/预算。ke负责分量问题，zhonghan负责基线/完整DKD与教师。
- missing-class：明确被移除的类、哪些训练目标看不到该类、transfer data来源及全类别/分项评估，不默认删除官方测试集类别。
- reduced-data：主流程完成后再排；教师用完整训练部分，学生50%/100%，三种方法共用学生子集索引。

所有试运行标为 development/pilot，不作为最终比较结果。先在验证集确定方案，正式测试集只按最终协议使用。教师不必与学生“同一随机seed”，但来源与选择规则必须记录。

## 8. Git 最小流程

只有 main 和三个人的固定 dev 作为日常工作分支。每个人在自己的分支反复修改、commit、push，不为小文档/每次提交新建分支或PR。下面以ke为例：
```sh
git switch ke-dev
git status
# 若有自己的修改，先检查并提交；然后同步共享代码
git fetch origin
git merge origin/main
# 开发、运行相关测试
git diff
git add <实际修改的文件>
git commit -m "说明本次改动"
git push
```
尖括号项需要替换，不能原样运行。个人分支尚未设置上游时只需首次 `git push -u origin ke-dev`。

完成一个连贯阶段再开PR。开放PR期间的push会自动增加到该PR，因此该阶段完结前不混入无关工作。至少一位队友review；合并用 Create a merge commit，保留dev分支。合并后各人在自己分支执行fetch/merge/test/push。不要从对方dev直接合入未审阅共享代码，也不要reset或force-push。

存在冲突时：先看文件主改人，协商最终行为，解决后重跑测试；不盲选ours/theirs。main若更新，不必每隔几分钟同步，在开始工作、接入共享模块、准备review和阶段合并后同步即可。

## 9. 今天可发放的任务与最终验收

ke 今天安排：
1. zhonghan：收尾PR4、确认共享泛化由你负责；先给出teacher/split兼容方案，不混入新实验。
2. yanpei：确认统一环境四项检查；在experiments/mnist/README.md写三组计划（CE/KD温度/missing-class），列出教师/学生结构和待定参数，不先训练大模型。
3. ke：完成reverse KD方案并review PR4；确认新增模型文件与接口输入，不重复实现现有KD/DKD。

首周结束判据：三人环境有验证记录；共享接口责任清楚；三条路径能做短程验证；数据边界和教师来源有校验；已有配置/日志/恢复证据；正式训练待定项有负责人。所有待办仍以实际提交和运行证据验收，不能用这份计划充当完成记录。
