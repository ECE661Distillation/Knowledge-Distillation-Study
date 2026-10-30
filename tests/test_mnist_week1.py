"""Provisional pilot limits and branch-independent shared-interface integration."""
import copy
import json
import pytest
import torch
from torch.utils.data import TensorDataset, Subset
import yaml

from experiments.mnist import run as runner
from src.utils import load_config


def test_week1_config_is_preliminary_and_bounded():
    config = load_config("configs/mnist/week1.yaml")
    runner._validate(config)
    assert config["purpose"] == "pilot"
    assert config["status"] == "provisional"
    assert config["formal_result"] is False
    assert config["training"]["epochs"] == 10
    assert config["training"]["batch_size"] == 128
    assert config["loss"] == {"name": "kd", "ce_weight": .5, "kd_weight": .5,
                              "temperature": 4., "warmup_epochs": 0}
    assert config["dataset"]["download"] is False
    assert "debug" not in config
    config["status"] = "approved"
    with pytest.raises(ValueError, match="provisional"):
        runner._validate(config)


@pytest.mark.parametrize("key,value", [("epochs", 11), ("max_seconds_per_method", 1801)])
def test_pilot_rejects_excessive_training(key, value):
    config = load_config("configs/mnist/week1.yaml")
    config["training"][key] = value
    with pytest.raises(ValueError):
        runner._validate(config)


@pytest.mark.parametrize("change", [{"purpose": "formal"}, {"formal_result": True}])
def test_formal_labels_fail_before_data_access(monkeypatch, tmp_path, change):
    config = load_config("configs/mnist/week1.yaml")
    config.update(change)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, "load_mnist_datasets",
                        lambda **kwargs: pytest.fail("Data accessed before classification validation"))
    with pytest.raises(ValueError):
        runner.run(path)


@pytest.mark.parametrize("branch", ["main", "ke-dev", "zhonghan-dev", "yanpei-dev"])
def test_staged_shared_workflow_records_branch_without_restricting_it(monkeypatch, tmp_path, branch):
    # Only provenance is simulated; the real working branch is never changed.
    real_check_output = runner.subprocess.check_output

    def read_git(args, *more, **kwargs):
        if args == ["git", "branch", "--show-current"]:
            return branch + "\n"
        return real_check_output(args, *more, **kwargs)

    monkeypatch.setattr(runner.subprocess, "check_output", read_git)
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
    assert json.loads((baseline_dir / "provenance.json").read_text())["branch"] == branch
    assert baseline["formal_result"] is False
    kd_dir, kd = runner.run(config_path, methods=["kd"], teacher_run=baseline_dir)
    assert kd["student_initializations_match"]
    assert kd["results"][0]["teacher_frozen_verified"]
    assert kd["results"][0]["teacher_checkpoint_sha256"] == baseline["results"][1]["checkpoint_sha256"]
    assert kd["baseline_run"] == str(baseline_dir)
    assert not kd["official_test_evaluated"] and not kd["formal_result"]
    history = (kd_dir / "kd/history.csv").read_text()
    assert "validation_ce" in history
    for result in baseline["results"] + kd["results"]:
        assert result["formal_result"] is False
        saved = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
        assert saved["config"]["formal_result"] is False
    original_manifest = manifest.read_bytes()
    manifest.write_text(json.dumps({"sha256": "different-split"}))
    with pytest.raises(ValueError, match="split fingerprint"):
        runner.run(config_path, methods=["kd"], teacher_run=baseline_dir)
    manifest.write_bytes(original_manifest)
    checkpoint = baseline["results"][1]["checkpoint_path"]
    with open(checkpoint, "ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        runner.run(config_path, methods=["kd"], teacher_run=baseline_dir)


@pytest.mark.parametrize("method", ["student", "teacher", "kd"])
def test_pilot_method_labels_and_checkpoints_stay_preliminary(tmp_path, method):
    from src.models.mlp import MNISTTeacher
    config = load_config("configs/mnist/week1.yaml")
    config["training"]["epochs"] = 1
    manifest = tmp_path / "pilot_split.json"
    manifest.write_text(json.dumps({"sha256": "synthetic-pilot-label-check"}))
    config["dataset"]["split_manifest"] = str(manifest)
    generator = torch.Generator().manual_seed(11)
    inputs = torch.rand(12, 1, 28, 28, generator=generator)
    labels = torch.arange(12) % 10
    training = TensorDataset(inputs[:8], labels[:8])
    validation = TensorDataset(inputs[8:], labels[8:])
    group = tmp_path / "run"
    group.mkdir()
    teacher = MNISTTeacher(.5) if method == "kd" else None
    _, result = runner._run_method(method, training, validation, config, group,
                                   tmp_path / "checkpoints", teacher)
    assert result["purpose"] == "pilot"
    assert result["result_classification"] == "preliminary"
    assert result["formal_result"] is False
    assert result["checkpoint_reload_verified"]
    saved = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
    assert saved["config"]["purpose"] == "pilot"
    assert saved["config"]["result_classification"] == "preliminary"
    assert saved["config"]["formal_result"] is False
