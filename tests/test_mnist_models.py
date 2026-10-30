"""MNIST architecture, gradient and checkpoint checks on synthetic CPU inputs."""
import pytest
import torch
from torch import nn

from src.models.mlp import MLP, MNISTStudent, MNISTTeacher
from src.utils import load_checkpoint, save_checkpoint


@pytest.mark.parametrize("kind,expected_parameters", [("student", 328810), ("teacher", 2395210)])
def test_mnist_architecture_gradient_and_checkpoint(kind, expected_parameters, tmp_path):
    torch.manual_seed(42)
    model = MNISTStudent() if kind == "student" else MNISTTeacher(dropout=0.5)
    assert sum(parameter.numel() for parameter in model.parameters()) == expected_parameters
    widths = [(layer.in_features, layer.out_features) for layer in model.net if isinstance(layer, nn.Linear)]
    hidden = 300 if kind == "student" else 1200
    assert widths == [(784, hidden), (hidden, hidden), (hidden, 10)]
    assert sum(isinstance(layer, nn.ReLU) for layer in model.net) == 2
    assert sum(isinstance(layer, nn.Dropout) for layer in model.net) == (0 if kind == "student" else 2)
    inputs = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 3, 6, 9])
    logits = model(inputs)
    assert logits.shape == (4, 10)
    loss = nn.functional.cross_entropy(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    with torch.no_grad():
        expected = model(inputs)
        assert torch.equal(expected, model(inputs.flatten(1)))
        assert torch.equal(expected, model(inputs))
    path = tmp_path / f"{kind}.pt"
    config = {"model": kind, "dropout": 0.5 if kind == "teacher" else 0.0}
    save_checkpoint(path, model, config)
    restored = MNISTStudent() if kind == "student" else MNISTTeacher(dropout=0.5)
    assert load_checkpoint(path, restored) == config
    restored.eval()
    with torch.no_grad():
        assert torch.equal(expected, restored(inputs))


def test_smoke_mlp_interface_and_default_architecture_are_preserved():
    assert MLP(4, 8, 3)(torch.zeros(2, 4)).shape == (2, 3)
    assert [(layer.in_features, layer.out_features)
            for layer in MLP().net if isinstance(layer, nn.Linear)] == [(784, 64), (64, 10)]


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("nan")])
def test_teacher_rejects_invalid_dropout(dropout):
    with pytest.raises(ValueError, match="dropout"):
        MNISTTeacher(dropout=dropout)
