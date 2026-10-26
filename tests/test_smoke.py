import math
import pytest
import torch
from scripts.smoke import run
from src.models import MLP
from src.utils import load_config

def test_training_and_checkpoint():
    loss, metrics = run()
    assert math.isfinite(loss)
    assert 0 <= metrics["accuracy"] <= 1
    assert metrics["examples"] == 16

def test_backward():
    model = MLP(4, 8, 3)
    loss = torch.nn.functional.cross_entropy(model(torch.randn(5, 4)), torch.tensor([0, 1, 2, 0, 1]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_config_rejects_non_mapping(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- item")
    with pytest.raises(ValueError):
        load_config(path)
