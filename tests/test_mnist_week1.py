"""Week 1 configuration guards and staged checkpoint reuse."""
import copy
import json

import pytest
import torch
from torch.utils.data import TensorDataset, Subset
import yaml

from experiments.mnist import run as runner
from src.utils import load_config


def test_week1_config_is_complete_and_bounded():
    config = load_config("configs/mnist/week1.yaml")
    runner._validate(config)
    assert config["training"]["epochs"] == 10
    assert config["training"]["batch_size"] == 128
    assert config["loss"] == {"temperature": 4.0, "kd_weight": .5}
    assert config["dataset"]["download"] is False
    assert "debug" not in config
    config["status"] = "provisional"
    with pytest.raises(ValueError, match="approved"):
        runner._validate(config)


@pytest.mark.parametrize("key,value", [("epochs", 11), ("max_seconds_per_method", 1801)])
def test_week1_rejects_excessive_training(key, value):
    config = load_config("configs/mnist/week1.yaml")
    config["training"][key] = value
    with pytest.raises(ValueError):
        runner._validate(config)


def test_staged_debug_run_reuses_teacher_and_matches_student_initialization(monkeypatch, tmp_path):
    # Isolate the workflow test from the real checkout branch; test guards separately.
    monkeypatch.setattr(runner, "branch_guard", lambda: None)
    config = copy.deepcopy(load_config("configs/mnist/debug.yaml"))
    config["training"]["epochs"] = 1
    config["debug"] = {"train_examples": 32, "validation_examples": 16}
    config["output_directory"] = str(tmp_path / "outputs")
    config["checkpoint_directory"] = str(tmp_path / "checkpoints")
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"sha256": "synthetic-split-for-integration-check"}))
    config["dataset"]["split_manifest"] = str(manifest)
    config_path = tmp_path / "debug.yaml"
    config_path.write_text(yaml.safe_dump(config))
    images = torch.linspace(0, 1, 64 * 28 * 28).reshape(64, 1, 28, 28)
    dataset = TensorDataset(images, torch.arange(64) % 10)

    def fake_datasets(**kwargs):
        assert kwargs["download"] is False
        return (Subset(dataset, list(range(32))),
                Subset(dataset, list(range(32, 48))),
                Subset(dataset, list(range(48, 64))))

    monkeypatch.setattr(runner, "load_mnist_datasets", fake_datasets)
    baseline_dir, baseline = runner.run(config_path, methods=["student", "teacher"])
    assert [row["method"] for row in baseline["results"]] == ["student", "teacher"]
    _, kd = runner.run(config_path, methods=["kd"], teacher_run=baseline_dir)
    assert kd["student_initializations_match"]
    assert kd["results"][0]["teacher_frozen_verified"]
    assert kd["results"][0]["teacher_checkpoint_sha256"] == baseline["results"][1]["checkpoint_sha256"]
    assert kd["baseline_run"] == str(baseline_dir)
    assert not kd["official_test_evaluated"]
    checkpoint = baseline["results"][1]["checkpoint_path"]
    with open(checkpoint, "ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        runner.run(config_path, methods=["kd"], teacher_run=baseline_dir)


@pytest.mark.parametrize("branch", ["main", "ke-dev", "zhonghan-dev"])
def test_branch_guard_rejects_other_branches(monkeypatch, branch):
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: branch + "\n")
    with pytest.raises(RuntimeError, match="Expected yanpei-dev"):
        runner.branch_guard()


def test_branch_guard_accepts_yanpei_branch(monkeypatch):
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: "yanpei-dev\n")
    runner.branch_guard()
