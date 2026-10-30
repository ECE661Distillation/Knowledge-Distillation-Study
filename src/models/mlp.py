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


class MNISTStudent(nn.Module):
    """Proposal student: two 300-unit ReLU hidden layers, raw class logits."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 300), nn.ReLU(),
            nn.Linear(300, 300), nn.ReLU(),
            nn.Linear(300, 10),
        )

    def forward(self, x):
        return self.net(x)


class MNISTTeacher(nn.Module):
    """Proposal teacher; explicitly choose dropout after each hidden ReLU."""
    def __init__(self, dropout):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be between 0 (inclusive) and 1 (exclusive)")
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 1200), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1200, 1200), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1200, 10),
        )

    def forward(self, x):
        return self.net(x)
