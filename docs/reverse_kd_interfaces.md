# ke / zhonghan：reverse KD 共享接口对照

2026-10-26 对照：main/ke-dev 为 `516da35`；PR #4 仍开放，查看的 zhonghan-dev 为 `1c19b8a`。以下为代码审查记录，不修改其分支。责任分配已在 [团队执行方案](team_execution_plan.md) 中明确：zhonghan 主改通用 split/teacher/训练底座，ke 提供 CIFAR-10 模型与接入，yanpei 提供 MNIST 接入；由 ke 发放安排，尚不代表队友已完成确认。

## 所有权与接入方案

| 模块 | PR #4 当前情况 | 下一步与协调责任 |
| --- | --- | --- |
| `src/models/resnet.py` | 仅 x4、depth 8/32，默认100类 | ke 在独立 `src/models/cifar_resnet.py` 实现标准20/56；不改现有 x4；公共导出新增时与 zhonghan 协调 |
| `src/data/cifar100.py` | 构建训练/验证 Subset，返回 manifest；dataset 标识固定 cifar100 | ke 负责 CIFAR-10 加载；zhonghan 主改 dataset-neutral helper，ke 负责 CIFAR-10 加载接入。不能只改标签就复用 CIFAR-100 数据/变换 |
| `src/train.py` | 新增 keyword-only teacher；监督调用保持兼容 | zhonghan 保持主改至 PR #4 完成；ke 接入既有接口，不另写 batch loop |
| `src/losses/kd.py` | logits/logits/T → 标量 KD | 复用；温度平方、方向、归约保持显式一致 |
| `src/losses/objective.py` | CE、KD、DKD、TCKD、NCKD 组合及 warmup | ke 使用 CE/KD；CIFAR-100 分量消融由两人确认系数、warmup、相同教师与预算，不重写已有分量 |
| `src/teacher.py` | 来源校验、模型构造固定 cifar100/resnet32x4/100类 | 由 zhonghan 负责泛化并维护 manifest 校验，ke 提供 CIFAR-10/resnet20 构造需求；绝不关闭校验来绕过不兼容 |
| `src/checkpoint.py` | epoch 边界保存模型/优化器/调度器/generator/RNG及 metadata | 复用；共同确认 dataset、architecture、role、config、split、teacher hash 等 metadata；旧 smoke API 保留 |
| `scripts/run_cifar100.py` | CIFAR-100 组装入口 | 保持原入口；ke 新增薄的 CIFAR-10 组装入口，共享可复用逻辑，不整份复制该脚本 |

预期训练调用（PR #4 合并后才可用）：监督 `train_epoch(student, loader, optimizer, objective.supervised, device)`；KD 在此基础上使用 `objective.distill` 并加 `teacher=teacher`。调用方把两个模型放到 device，每轮调用 `objective.begin_epoch(epoch)`。

## 开始正式接入前，与 zhonghan 确认

- [ ] zhonghan 交付 teacher loader 的多数据集支持方案，ke review 来源与划分校验。
- [ ] zhonghan 交付通用 split helper，明确 manifest 版本、dataset ID 和旧 CIFAR-100 兼容性。
- [ ] ResNet20/56 构造参数、公共导出与模型 registry 接入点；不改变既有 x4 架构。
- [ ] CIFAR-10 的划分/增强/种子/预算/KD权重；CIFAR-100 分量消融单独确认，不要求两个数据集共用数值超参数。
- [ ] PR #4 到 main 的合并时机；未合并时 ke 先做独立模型和数据测试。

以上待办需团队确认。此任务没有发送消息或替队友确认分工。

## 本周顺序

- 周一 10/26：方案和接口对照（已写）；团队确认仍待完成。
- 周二：ResNet20/56 与合成数据模型测试。
- 周三：CIFAR-10 数据加载与固定划分测试。
- 周四：审阅/接收共享代码；若 PR #4 未完成，不强行接入。
- 周五：短程 CE、保存与恢复检查。
- 周六：reverse KD 小批量/短程接线检查。
- 周日：阶段总结和一份阶段 PR；正式多种子实验待协议确认后安排。

## Git 工作方式

一直使用 ke-dev，累计相关修改。不直接合并 zhonghan-dev，不提前修改其共享文件；共享代码通过已review的 main 接收。同步前先提交自己的修改，然后 `git fetch origin`、`git merge origin/main`，运行测试后再 push。阶段完成才开 PR，合并用 merge commit 并保留个人开发分支。
