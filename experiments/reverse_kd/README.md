# CIFAR-10 Reverse KD（ke）

## 问题与比较组

研究较小的 ResNet-20 教师是否能提升较大的 ResNet-56 学生。先比较学生自身的监督基线与 reverse KD；不预设蒸馏一定有效。

| ID | 模型与角色 | 目标 | 用途 |
| --- | --- | --- | --- |
| teacher-ce | ResNet-20，10 类 | CE | 训练并验证固定教师；记录其准确率与规模 |
| student-ce | ResNet-56，10 类 | CE | 主要对照组 |
| student-kd | 同结构 ResNet-56，固定 ResNet-20 教师 | 明确加权的 CE + 经典 KD | 与 student-ce 配对比较 |

DKD 不属于本实验的首轮主比较。ResNet-20/56 使用 CIFAR 标准宽度，不能用 CIFAR-100 的 8x4/32x4 替代。已实现 Option A shortcut 的标准宽度模型；具体结构、初始化与出处见 [模型说明](../../docs/cifar10_models.md)。正式实验使用前需固定该实现约定。

## 公平比较与数据边界

- 训练/验证均来自 CIFAR-10 官方训练集；官方测试集仅在协议确定后用于最终评估，不用于选温度或权重。
- 教师和两种学生使用同一固定训练/验证划分，教师只访问训练部分；不把 CIFAR-100 的索引或归一化参数照搬到 CIFAR-10。
- student-ce 与 student-kd 配对使用相同学生初始化、训练种子、数据顺序/增强和训练预算。保存初始状态及独立 loader generator，避免构建/加载教师改变学生随机状态。
- 首轮固定每个配对种子对应的教师；教师训练 seed 与学生 seed 分开记录。先共享一个验证合格的教师，之后明确教师变动是否属于研究变量。
- KD 时教师 eval、冻结参数、no-grad，与学生接收同一批增强输入；教师 BN 不更新。训练预算匹配学生更新次数，另报 KD 额外耗时。
- 模型选择使用相同验证指标与规则，不能对一种方法报 best、另一种报 last。

## 尚待确认的参数（不是正式运行配置）

正式 `configs/cifar10/example.yaml` 仍为设计模板，不能直接运行。新增 `ce_pilot.yaml` / `kd_pilot.yaml` 只用于少量batch接线，其参数不属于正式协议。

| 项目 | 当前状态 | 确认时记录 |
| --- | --- | --- |
| 划分 | 待确认 | 验证比例、分层方式、split seed、索引及 SHA-256 |
| 预处理 | 待确认 | CIFAR-10 归一化、训练增强、验证变换 |
| 随机种子 | 待确认 | 配对训练 seed 列表、teacher seed；模板 42 为示例 |
| 优化器与调度 | 待确认 | SGD 等选择、lr、momentum、weight decay、schedule |
| 训练预算 | 待确认 | batch size、epoch、checkpoint 选择、设备 |
| KD | 待确认 | 温度、CE/KD 权重、warmup、验证选参预算 |
| 教师标准 | 待确认 | 完整训练定义、验证指标与来源 manifest |

PR #4 当前 KD 实现为 `T² * KL(teacher || student)`，按 batch mean 归约；CE 与 KD 在调用端独立加权。这是代码接口记录，不代表其权重/温度已获团队批准。优先复用该实现，不再定义第二个 kd_loss。

## 交付与验收

1. **模型**：实现 ResNet-20/56；输入 `[N,3,32,32]`、输出原始 logits `[N,10]`；验证前向、反向、参数量及结构。
2. **数据**：固定划分、无训练/验证重叠、验证无随机增强、保存/复验 manifest。先用人工 targets 测试，不依赖下载。
3. **接入**：共享代码经 PR #4 审阅合并 main 后接收；实现 CIFAR-10 的薄入口，复用训练/评估/损失/检查点，不复制训练循环。
4. **调试**：合成数据验证后，再做明确标为 development 的少量真实数据/短程运行；验证中断恢复及教师冻结，不把调试准确率当研究结果。
5. **正式实验**：参数协议确认后运行教师及配对学生比较；记录每个 seed、验证/最终测试准确率、参数量、FLOPs 定义、训练曲线和耗时。报告学生 KD 相对 CE 的配对准确率差，完整呈现正负结果。

运行数据、权重和日志保存在被忽略的 data/、checkpoints/、outputs/。只提交小型摘要和复现说明；禁止覆盖其他运行。

## 当前进度（2026-10-29）

已合入最新main，保留ResNet20/56；新增CIFAR-10训练/验证数据、pilot配置与薄入口，复用共享CIFAR运行器、训练/评估、KD、教师校验、恢复与记录。详细文件责任、兼容性变化和运行步骤见 [CIFAR-10接入说明](../../docs/cifar10_pipeline.md)。

CPU/MPS合成接线与真实CIFAR-10少量batch的CE/KD均已验证；另完成20张真实图片的CPU恢复一致性检查，见 [真实pilot摘要](../../results/cifar10_real_pilot_checks_20261029.json)。这些均不是正式实验结果。正式超参数、完整教师、多seed比较和最终测试评估仍待完成。旧[接口对照](../../docs/reverse_kd_interfaces.md)与[团队周计划](../../docs/team_execution_plan.md)是10/26规划记录，最新实现状态以本说明为准。
