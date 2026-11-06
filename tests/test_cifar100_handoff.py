"""Teacher handoff checks use synthetic fixtures, never a claimed trained model."""
import copy
import json

import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from scripts import verify_cifar100_teacher as handoff
import src.teacher as teacher_module
from src.data.cifar100 import split_manifest
from src.evaluate import evaluate
from src.utils import load_config, save_checkpoint, sha256_file


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    config = load_config("configs/cifar100/baseline_candidate.yaml")
    config["device"] = "cpu"
    config["dataset"]["validation_fraction"] = 0.2
    config["training"].update(epochs=2, batch_size=4)
    targets = torch.arange(20) % 4
    data = TensorDataset(torch.arange(60).reshape(20, 3).float() / 60, targets)
    split = split_manifest(targets, 0.2, 42)
    validation = Subset(data, split["validation_indices"])
    model = torch.nn.Linear(3, 100)
    metrics = evaluate(model, DataLoader(validation, batch_size=4))
    source = copy.deepcopy(config)
    source["status"] = "agreed"  # Fixture only, not a real research approval.
    checkpoint, manifest_path, split_path = (tmp_path / name for name in
                                            ("relocated.pt", "manifest.json", "split.json"))
    save_checkpoint(checkpoint, model, source)
    manifest = {
        "version": 1, "role": "teacher", "architecture": "resnet32x4",
        "num_classes": 100, "dataset": "cifar100", "config": source,
        "purpose": "baseline", "training_complete": True, "completed_epochs": 2,
        "best_epoch": 1, "split_sha256": split["sha256"],
        "checkpoint_path": "/sender/machine/original/best.pt",
        "checkpoint_sha256": sha256_file(checkpoint),
        "validation_accuracy": metrics["accuracy"],
        "validation_cross_entropy": metrics["cross_entropy"],
        "validation_examples": len(validation), "source": {"run_id": "synthetic-fixture"},
    }
    manifest_path.write_text(json.dumps(manifest))
    split_path.write_text(json.dumps(split))
    monkeypatch.setattr(handoff, "cifar100_training_sets", lambda root, fraction, seed, download: (
        pytest.fail("Verification must not download data") if download else
        (Subset(data, split["train_indices"]), validation, split)))
    monkeypatch.setattr(teacher_module, "resnet32x4", lambda: torch.nn.Linear(3, 100))

    def check(**overrides):
        options = {"checkpoint_sha256": sha256_file(checkpoint),
                   "manifest_sha256": sha256_file(manifest_path), "minimum_accuracy": 0.0}
        options.update(overrides)
        return handoff.verify(config, checkpoint, manifest_path, split_path, **options)

    return config, manifest, manifest_path, split_path, checkpoint, check


def test_relocated_teacher_is_rechecked_without_modifying_originals(artifacts):
    config, _, path, split_path, checkpoint, check = artifacts
    original_config = copy.deepcopy(config)
    before = [p.read_bytes() for p in (path, split_path, checkpoint)]
    report = check()
    assert report["research_teacher_checks_passed"] and report["frozen"]
    assert not report["protocol_approval_granted"] and not report["test_set_used"]
    assert not report["is_research_result"] and config == original_config
    assert [p.read_bytes() for p in (path, split_path, checkpoint)] == before


@pytest.mark.parametrize("field", ["checkpoint_sha256", "manifest_sha256"])
def test_sender_hash_is_required_and_checked_before_data(artifacts, monkeypatch, field):
    *_, check = artifacts
    monkeypatch.setattr(handoff, "cifar100_training_sets", lambda *a: pytest.fail("Opened data"))
    with pytest.raises(ValueError, match="SHA-256"):
        check(**{field: "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        check(**{field: ""})


@pytest.mark.parametrize("value", [None, True, -0.1, 1.1, float("nan")])
def test_quality_threshold_is_explicit_and_validated(artifacts, value):
    *_, check = artifacts
    with pytest.raises(ValueError, match="minimum_accuracy"):
        check(minimum_accuracy=value)


def test_teacher_below_quality_threshold_is_rejected(artifacts):
    *_, check = artifacts
    with pytest.raises(ValueError, match="threshold"):
        check(minimum_accuracy=1.0)


def test_incomplete_and_development_teachers_cannot_pass_formal_checks(artifacts):
    _, manifest, path, _, checkpoint, check = artifacts
    manifest["training_complete"] = False
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="non-research"):
        check()
    manifest.update(purpose="development", training_complete=True)
    manifest["config"]["purpose"] = "development"
    payload = torch.load(checkpoint, weights_only=True)
    payload["config"] = manifest["config"]
    torch.save(payload, checkpoint)
    manifest["checkpoint_sha256"] = sha256_file(checkpoint)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="non-research"):
        check()


def test_explicit_development_override_never_certifies_research(artifacts):
    _, manifest, path, _, checkpoint, check = artifacts
    manifest["purpose"] = manifest["config"]["purpose"] = "development"
    payload = torch.load(checkpoint, weights_only=True)
    payload["config"] = manifest["config"]
    torch.save(payload, checkpoint)
    manifest["checkpoint_sha256"] = sha256_file(checkpoint)
    path.write_text(json.dumps(manifest))
    report = check(allow_development=True)
    assert report["development_override_used"]
    assert not report["research_teacher_checks_passed"]


def test_modified_split_and_false_validation_metrics_are_rejected(artifacts):
    _, manifest, path, split_path, _, check = artifacts
    original_split = split_path.read_text()
    split = json.loads(original_split)
    split["train_indices"][0] = -1
    split_path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="split manifest checksum"):
        check()
    split_path.write_text(original_split)
    manifest["validation_cross_entropy"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cross entropy differs"):
        check()
