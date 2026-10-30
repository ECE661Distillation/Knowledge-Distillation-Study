import copy
import json
import pytest
import torch
from scripts import run_cifar100 as runner
import src.teacher as teacher_module
from src.teacher import read_teacher_spec, load_teacher
from src.utils import load_config, save_checkpoint, sha256_file


@pytest.fixture
def teacher_files(tmp_path, monkeypatch):
    config = load_config("configs/cifar100/baseline_pilot.yaml")
    model = torch.nn.Linear(4, 100)
    checkpoint = tmp_path / "teacher.pt"
    manifest_path = tmp_path / "teacher.json"
    save_checkpoint(checkpoint, model, config)
    manifest = {"version": 1, "role": "teacher", "architecture": "resnet32x4", "num_classes": 100,
                "dataset": "cifar100", "config": config, "purpose": "pilot",
                "split_sha256": "shared-split", "checkpoint_sha256": sha256_file(checkpoint),
                "validation_accuracy": 0.1, "validation_cross_entropy": 4.0,
                "validation_examples": 100, "training_complete": True, "completed_epochs": 1}
    manifest_path.write_text(json.dumps(manifest))
    student = copy.deepcopy(config)
    student.update(teacher_checkpoint=str(checkpoint), teacher_manifest=str(manifest_path),
                   allow_unvalidated_teacher=True)
    monkeypatch.setattr(teacher_module, "resnet32x4", lambda: torch.nn.Linear(4, 100))
    split = {"sha256": "shared-split", "validation_fraction": 0.1, "split_seed": 42}
    return student, manifest, manifest_path, split


def test_teacher_is_frozen_and_constructor_preserves_student_rng(teacher_files):
    config, manifest, path, split = teacher_files
    spec = read_teacher_spec(config)
    before = torch.get_rng_state().clone()
    teacher = load_teacher(spec, split, "cpu", 100)
    assert torch.equal(before, torch.get_rng_state())
    assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())


@pytest.mark.parametrize("key,value", [("role", "student"), ("architecture", "resnet8x4"),
    ("num_classes", 10), ("dataset", "cifar10"), ("checkpoint_sha256", "0" * 64),
    ("validation_accuracy", float("nan"))])
def test_wrong_teacher_provenance_is_rejected(teacher_files, key, value):
    config, manifest, path, split = teacher_files
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_teacher_spec(config)


def test_wrong_split_and_changed_checkpoint_are_rejected(teacher_files):
    config, manifest, path, split = teacher_files
    spec = read_teacher_spec(config)
    with pytest.raises(ValueError, match="split mismatch"):
        load_teacher(spec, {**split, "sha256": "other-split"}, "cpu", 100)
    with pytest.raises(ValueError, match="split_seed"):
        load_teacher(spec, {**split, "split_seed": 43}, "cpu", 100)
    checkpoint = torch.load(config["teacher_checkpoint"], weights_only=True)
    checkpoint["model"]["weight"].add_(1)
    torch.save(checkpoint, config["teacher_checkpoint"])
    with pytest.raises(ValueError, match="changed after"):
        load_teacher(spec, split, "cpu", 100)


def test_nonfinite_checkpoint_state_is_rejected(teacher_files):
    config, manifest, path, split = teacher_files
    checkpoint = torch.load(config["teacher_checkpoint"], weights_only=True)
    checkpoint["model"]["weight"][0, 0] = float("nan")
    torch.save(checkpoint, config["teacher_checkpoint"])
    manifest["checkpoint_sha256"] = sha256_file(config["teacher_checkpoint"])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="non-finite state"):
        load_teacher(read_teacher_spec(config), split, "cpu", 100)


def test_development_teacher_never_qualifies_as_a_research_teacher(teacher_files):
    config, manifest, path, split = teacher_files
    config.update(purpose="baseline", status="agreed", allow_unvalidated_teacher=True)
    with pytest.raises(ValueError, match="non-research"):
        read_teacher_spec(config)
    with pytest.raises(ValueError, match="unvalidated teacher"):
        runner.validate_config(config)


def test_completed_baseline_teacher_requires_complete_shared_validation(teacher_files):
    config, manifest, path, split = teacher_files
    manifest["purpose"] = manifest["config"]["purpose"] = "baseline"
    manifest["config"]["status"] = "agreed"
    save_checkpoint(config["teacher_checkpoint"], torch.nn.Linear(4, 100), manifest["config"])
    manifest["checkpoint_sha256"] = sha256_file(config["teacher_checkpoint"])
    path.write_text(json.dumps(manifest))
    config.update(purpose="baseline", status="agreed", allow_unvalidated_teacher=False)
    spec = read_teacher_spec(config)
    with pytest.raises(ValueError, match="complete shared validation"):
        load_teacher(spec, split, "cpu", 101)
    load_teacher(spec, split, "cpu", 100)
