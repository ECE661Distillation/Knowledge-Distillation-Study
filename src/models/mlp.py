import torch
from torch import nn

class MLP(nn.Module):
    """Small configurable classifier; accepts flattened or image inputs."""
    def __init__(self, input_dim=784, hidden_dim=64, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(input_dim, hidden_dim),
                                 nn.ReLU(), nn.Linear(hidden_dim, num_classes))

    def forward(self, x):
        return self.net(x)
