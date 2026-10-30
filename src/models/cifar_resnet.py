"""CIFAR ResNet-20/56 with parameter-free Option A shortcuts.

Architecture: He et al., section 4.2, https://arxiv.org/abs/1512.03385.
Implementation conventions and parameter counts: experiments/reverse_kd/README.md.
Import directly from this module until shared model exports are coordinated.
"""
from torch import nn
from torch.nn import functional as F


class _OptionAShortcut(nn.Module):
    """Stride-2 subsampling followed by symmetric zero padding in channels."""

    def forward(self, inputs):
        channels = inputs.shape[1]
        return F.pad(inputs[:, :, ::2, ::2], (0, 0, 0, 0, channels // 2, channels // 2))


class _BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity() if stride == 1 else _OptionAShortcut()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs):
        residual = self.shortcut(inputs)
        hidden = self.relu(self.bn1(self.conv1(inputs)))
        return self.relu(self.bn2(self.conv2(hidden)) + residual)


class CifarResNet(nn.Module):
    """32x32 RGB batches -> raw class logits; depths 20/56, standard CIFAR width.

    Class count is explicit in checkpoints/configs (default 10). No pretrained
    weights, feature adapters, ImageNet stem or softmax are included.
    """

    def __init__(self, depth, num_classes=10):
        super().__init__()
        if isinstance(depth, bool) or not isinstance(depth, int) or depth not in (20, 56):
            raise ValueError("depth must be 20 or 56")
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be an integer >= 2")
        self.depth = depth
        self.num_classes = num_classes
        blocks = (depth - 2) // 6
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._stage(16, 16, blocks, stride=1)
        self.layer2 = self._stage(16, 32, blocks, stride=2)
        self.layer3 = self._stage(32, 64, blocks, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _stage(in_channels, out_channels, blocks, stride):
        return nn.Sequential(
            _BasicBlock(in_channels, out_channels, stride),
            *(_BasicBlock(out_channels, out_channels) for _ in range(blocks - 1)),
        )

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (3, 32, 32) or inputs.shape[0] == 0:
            raise ValueError("Expected nonempty [batch, 3, 32, 32] inputs")
        hidden = self.relu(self.bn1(self.conv1(inputs)))
        hidden = self.layer3(self.layer2(self.layer1(hidden)))
        return self.fc(self.pool(hidden).flatten(1))


def resnet20(num_classes=10):
    return CifarResNet(20, num_classes)


def resnet56(num_classes=10):
    return CifarResNet(56, num_classes)
