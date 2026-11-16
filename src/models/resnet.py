"""CIFAR x4 ResNets matching MDistiller's architecture; see docs/cifar100.md.

Unlike the reference's feature-distillation API, forward returns only raw logits.
State-dict names/shapes match its basic-block resnet8x4/resnet32x4 models.
"""
import torch
from torch import nn
from torch.nn import functional as F


class _BatchNorm2d(nn.BatchNorm2d):
    def forward(self, inputs):
        if inputs.device.type != "tpu" or not self.training or not self.track_running_stats:
            return super().forward(inputs)

        # Some TorchTPU kernels normalize correctly but leave the running buffers stale.
        # Use the regular training operation without buffers, then update them explicitly.
        output = F.batch_norm(inputs, None, None, self.weight, self.bias, True, 0.0, self.eps)
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            momentum = self.momentum
            if momentum is None:
                momentum = 1.0 / float(self.num_batches_tracked)
            variance, mean = torch.var_mean(inputs, dim=(0, 2, 3), correction=1)
            self.running_mean.lerp_(mean, momentum)
            self.running_var.lerp_(variance, momentum)
        return output


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = _BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = _BatchNorm2d(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                _BatchNorm2d(channels),
            )

    def forward(self, inputs):
        residual = inputs if self.downsample is None else self.downsample(inputs)
        hidden = self.relu(self.bn1(self.conv1(inputs)))
        return self.relu(self.bn2(self.conv2(hidden)) + residual)


class CifarResNetX4(nn.Module):
    """32x32 RGB -> [batch, num_classes]; 32-channel stem, 64/128/256 stages."""
    def __init__(self, depth, num_classes=100):
        super().__init__()
        if depth not in (8, 32):
            raise ValueError("This project currently supports x4 depths 8 and 32")
        blocks = (depth - 2) // 6
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        self.bn1 = _BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._stage(32, 64, blocks, stride=1)
        self.layer2 = self._stage(64, 128, blocks, stride=2)
        self.layer3 = self._stage(128, 256, blocks, stride=2)
        self.avgpool = nn.AvgPool2d(8)
        self.fc = nn.Linear(256, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _stage(in_channels, channels, count, stride):
        return nn.Sequential(
            BasicBlock(in_channels, channels, stride),
            *(BasicBlock(channels, channels) for _ in range(count - 1)),
        )

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1:] != (3, 32, 32):
            raise ValueError("CIFAR ResNet expects [batch, 3, 32, 32]")
        hidden = self.relu(self.bn1(self.conv1(inputs)))
        hidden = self.layer3(self.layer2(self.layer1(hidden)))
        return self.fc(self.avgpool(hidden).flatten(1))


def resnet8x4(num_classes=100):
    return CifarResNetX4(8, num_classes)


def resnet32x4(num_classes=100):
    return CifarResNetX4(32, num_classes)
