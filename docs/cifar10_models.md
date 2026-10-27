# CIFAR-10 ResNet-20/56 模型实现

## 来源与具体结构

架构依据 [He 等，Deep Residual Learning for Image Recognition，§4.2](https://arxiv.org/abs/1512.03385)：CIFAR 的 6n+2 深度、16/32/64 通道、阶段转换 stride 2 和 Option A shortcut。本实现独立编写，不复制第三方代码；不声称复现论文准确率。

| 模型 | 每阶段块数 | Conv/Linear 层数 | 可训练参数（10类，含BN仿射参数） |
| --- | --- | --- | --- |
| ResNet-20 | 3/3/3 | 19 Conv + 1 Linear | 269,722 |
| ResNet-56 | 9/9/9 | 55 Conv + 1 Linear | 853,018 |

采用 post-activation block：Conv-BN-ReLU-Conv-BN，加残差后 ReLU。首层为 3x3/16通道，无 ImageNet max-pool。每阶段特征尺寸为32/16/8，最后全局均值池化和分类层输出原始 logits，不加 softmax。

实现约定：Option A 转换对空间隔点采样，输入通道在输出通道中居中放置、两侧补零；不增加可学习参数。Conv 无 bias、Kaiming normal fan_out/ReLU；BN weight=1/bias=0；Linear normal std=0.01、bias=0。上述精确初始化和通道放置属于显式实现约定，训练前应冻结；不能静默换成1x1投影并沿用旧checkpoint。AdaptiveAvgPool2d(1) 用于固定32x32输入，输入检查拒绝其他尺寸和空batch。

此模型与 zhonghan 的 ResNet-8x4/32x4 分开，不改变其宽度或 state-dict。暂不修改共享 `src/models/__init__.py`，直接导入：
```python
from src.models.cifar_resnet import resnet20, resnet56
teacher = resnet20(num_classes=10)
student = resnet56(num_classes=10)
```

## 本地验证

在统一 Conda 环境中运行：
```sh
conda activate ece661-kd
python -m pytest -q
python -m scripts.smoke_cifar10_models --device cpu
# 仅在 MPS 可用时
python -m scripts.smoke_cifar10_models --device mps
```
模型测试验证参数量、深度、各阶段尺寸、Option A 数据/梯度、全部参数梯度有限、optimizer 更新、checkpoint参数/BN缓冲区恢复及CPU预测完全一致；也检查非法深度、类别数与输入。

Smoke 调用已有监督 train_epoch/evaluate，不复制训练循环。每模型8张合成图片、batch=4、单轮，临时保存并准确恢复模型状态；不下载数据、不运行KD、不产生可用教师。lr/seed只是调试设置，不是正式配置。MPS检查仅验证执行和状态保存，不声称CPU/MPS数值相同或可逐位重放。

正式数据、训练超参数、模型选择、标准化、教师来源和完整训练恢复仍按 [reverse KD方案](../experiments/reverse_kd/README.md) 与共享接口计划推进。当前模型state-dict不承诺兼容外部pretrained权重。

2026-10-26 实测：统一环境版本检查通过，全部25项pytest通过；CPU和MPS上两个模型的训练/评估/状态恢复均通过。小型记录见 [验证摘要](../results/cifar10_model_checks.json)。这些合成图片上的accuracy不反映CIFAR-10泛化性能。
