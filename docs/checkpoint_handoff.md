# CIFAR-100 教师交接

DZH 维护教师来源与交接记录，Ke 复用同一教师进行分量消融。当前尚无完成正式训练并通过质量审阅的教师；任何 pilot/development 教师只能用于明确标记的小规模接线检查。

## 交付包

在团队确定的私有存储位置分享，不把文件加入普通 Git 历史。实际上传前须取得用户确认。

| 文件 | 用途 |
| --- | --- |
| best.pt | 最佳验证模型；记录其 SHA-256 与最佳 epoch |
| teacher_manifest.json | runner 输出的原始教师来源、完整训练状态、配置、划分与验证指标 |
| config.yaml、split.json | 实际训练配置与精确划分索引 |
| metrics.jsonl、metadata.json、environment.txt | 曲线、代码版本、环境和设备依据 |

若最后一个恢复目录的 summary.json 指向较早目录中的最佳模型，以其路径与 SHA 为准，保留原始来源。last.pt 用于原训练状态恢复，可另行备份；它不能替代只含模型/config 的 best.pt 作为 teacher_checkpoint。

teacher_manifest.json 的 checkpoint_path 可能包含训练机的原路径。接收方使用自己的 teacher_checkpoint/teacher_manifest 配置路径，loader 根据实际文件校验值检查，不要求那个原路径在接收机存在。不要为“修正路径”改写 config 或 manifest；这会改变来源信息/manifest SHA，并破坏既有学生运行的恢复身份。

## Git 中只记录小型交接索引

正式教师就绪后，在 results/ 下提交小型 JSON/Markdown 索引，包含：访问方式（不含密码或令牌）、checkpoint/manifest SHA-256、模型/参数量、训练 seed、配置/划分/代码校验值、完成轮数、最佳 epoch、完整验证准确率/CE、teacher 未接触验证/测试的说明，以及质量审阅人。当前不生成带有虚构指标或访问链接的正式索引。

## 接收端检查

1. 使用 ece661-kd，运行 scripts.check_environment 和测试。
2. 取得原始 best.pt 与 teacher_manifest.json，分别检查 SHA-256 是否与交接索引一致。不同操作系统可用 Python hashlib；Mac 也可执行 shasum -a 256 <file>。
3. 在已确认的学生配置中设置本地 teacher_checkpoint 和 teacher_manifest 路径，保持 allow_unvalidated_teacher: false。正式学生运行会检查：CE 教师、ResNet-32x4/100 类、完成全部配置轮数、完整训练部分与完整共享验证、相同划分、checkpoint/config/manifest 一致，以及有限模型状态。
4. 先执行明确标记的短程接线检查。Ke 的消融与 DZH 的 KD/DKD 必须记录相同 checkpoint SHA、manifest SHA 和 split SHA。

不要用教师“能加载”代替质量检查。不要用在全部 50,000 张训练图片上训练的外部权重替换仅看过共享训练部分的教师；它已经见过本项目的拟定验证图片。
