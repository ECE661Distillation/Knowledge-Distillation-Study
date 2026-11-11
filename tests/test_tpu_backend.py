"""Backend failure and checkpoint plumbing; real TPU tests use the trial script."""
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

import src.accelerator as accelerator
import src.checkpoint as checkpoints
from scripts import run_cifar100 as runner
from src.utils import choose_device, load_config


def test_missing_tpu_package_fails_before_dataset_access(monkeypatch):
    monkeypatch.delattr(torch, "tpu", raising=False)
    def missing(name):
        raise ImportError("fixture: native backend not installed")
    monkeypatch.setattr(accelerator.importlib, "import_module", missing)
    monkeypatch.setattr(runner, "cifar100_training_sets", lambda *a: pytest.fail("Opened data"))
    with pytest.raises(ValueError, match="TPU requires"):
        runner.run("configs/cifar100/tpu_smoke.yaml", "student", download=True)


def test_explicit_tpu_uses_highest_precision_and_checks_hardware(monkeypatch):
    precision = []
    selected = []
    device = SimpleNamespace(type="tpu", index=None)
    api = SimpleNamespace(current_accelerator=lambda: device, is_available=lambda: True,
                          device_count=lambda: 1, set_device_index=selected.append)
    fake = SimpleNamespace(tpu=object(), device=lambda name: device, accelerator=api,
                           set_float32_matmul_precision=precision.append)
    monkeypatch.setattr(accelerator, "torch", fake)
    assert accelerator.choose_tpu("tpu") is device
    assert precision == ["highest"]
    device.index = 0
    assert accelerator.choose_tpu("tpu:0") is device
    assert selected == [0]
    api.is_available = lambda: False
    with pytest.raises(ValueError, match="unavailable"):
        accelerator.choose_tpu("tpu")
    api.is_available = lambda: True
    device.index = 1
    with pytest.raises(ValueError, match="index"):
        accelerator.choose_tpu("tpu:1")


def test_tpu_smoke_is_bounded_and_nonformal():
    config = load_config("configs/cifar100/tpu_smoke.yaml")
    runner.validate_config(config)
    assert config["purpose"] == "pilot" and config["status"] == "provisional"
    assert config["pilot"] == {"train_batches": 2, "validation_batches": 2}
    assert config["training"]["batch_size"] == 64
    assert config["dataset"]["validation_fraction"] == 0.1
    assert config["dataset"]["split_seed"] == config["seed"] == 42


def test_portable_state_preserves_input_and_state_dict_metadata(monkeypatch):
    cpu_value = torch.tensor([3.0])
    class DeviceTensor:
        device = SimpleNamespace(type="tpu")
        def detach(self): return self
        def cpu(self): return cpu_value
    original_tensor = DeviceTensor()
    state = OrderedDict(weight=original_tensor)
    state._metadata = {"": {"version": 1}}
    original = {"model": state, "optimizer": [({"momentum": original_tensor},)]}
    monkeypatch.setattr(accelerator, "torch", SimpleNamespace(Tensor=DeviceTensor))
    result = accelerator.portable_checkpoint(original)
    assert result["model"]["weight"] is cpu_value
    assert result["optimizer"][0][0]["momentum"] is cpu_value
    assert result["model"]._metadata == state._metadata
    assert original["model"]["weight"] is original_tensor
    assert original["optimizer"][0][0]["momentum"] is original_tensor


def test_tpu_rng_is_saved_and_restored_with_training_state(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    generator = torch.Generator().manual_seed(42)
    fake_rng = torch.tensor([1, 8, 19], dtype=torch.uint8)
    restored = []
    monkeypatch.setattr(checkpoints, "tpu_initialized", lambda: True)
    monkeypatch.setattr(checkpoints, "get_tpu_rng", lambda: fake_rng)
    monkeypatch.setattr(checkpoints, "set_tpu_rng", lambda state: restored.append(state.clone()))
    path = tmp_path / "last.pt"
    identity = {"role": "student", "config": {"device": "tpu"}}
    checkpoints.save_training_state(path, model, optimizer, None, generator, **identity, epoch=1)
    payload = torch.load(path, weights_only=True)
    assert torch.equal(payload["rng"]["tpu"], fake_rng)
    checkpoints.load_training_state(path, model, optimizer, None, generator, expected=identity)
    assert len(restored) == 1 and torch.equal(restored[0], fake_rng)
    target = torch.nn.Linear(2, 3)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    target_optimizer = torch.optim.SGD(target.parameters(), lr=0.1, momentum=0.9)
    monkeypatch.setattr(checkpoints, "tpu_initialized", lambda: False)
    with pytest.raises(ValueError, match="Cannot restore TPU RNG"):
        checkpoints.load_training_state(path, target, target_optimizer, None, generator, expected=identity)
    assert all(torch.equal(target.state_dict()[k], v) for k, v in before.items())
