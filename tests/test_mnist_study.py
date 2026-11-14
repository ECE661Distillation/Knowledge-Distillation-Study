"""Offline checks for fair comparisons, missing-class access and saved metrics."""
import copy
import csv
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import Subset, TensorDataset
import yaml

from experiments.mnist import study
from src.utils import load_config


class Digits(TensorDataset):
    def __init__(self, count=80):
        self.targets = torch.arange(count) % 10
        generator = torch.Generator().manual_seed(17)
        super().__init__(torch.rand(count, 1, 28, 28, generator=generator), self.targets)


@pytest.fixture
def setup_study(tmp_path, monkeypatch):
    base = copy.deepcopy(load_config("configs/mnist/debug.yaml"))
    base["training"]["epochs"] = 1
    base["debug"] = {"train_examples": 40, "validation_examples": 20}
    base["output_directory"] = str(tmp_path / "outputs")
    base["checkpoint_directory"] = str(tmp_path / "checkpoints")
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"sha256": "offline-study-split"}))
    base["dataset"]["split_manifest"] = str(manifest)
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base))
    cfg = {"base_config": str(base_path), "temperatures": [1, 4],
           "missing_class": {"selection_seed": 42, "temperature": 4.0}}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(cfg))
    data = Digits()

    class ForbiddenTest:
        def __getitem__(self, _):
            pytest.fail("Official test examples were accessed")

        def __len__(self):
            pytest.fail("Official test data was inspected")

    def datasets(**kwargs):
        assert kwargs["download"] is False
        return Subset(data, list(range(40))), Subset(data, list(range(40, 60))), ForbiddenTest()

    monkeypatch.setattr(study, "load_mnist_datasets", datasets)
    return path, cfg, base, data


def test_missing_class_filter_preserves_split_order_and_rng():
    data = Digits()
    train = Subset(data, [19, 2, 11, 0, 3, 12, 15, 4])
    before = torch.get_rng_state().clone()
    restricted, digit = study.restrict_training(train, 42)
    assert torch.equal(before, torch.get_rng_state())
    assert digit == 2
    assert restricted.indices == [19, 11, 0, 3, 15, 4]
    assert train.indices == [19, 2, 11, 0, 3, 12, 15, 4]
    assert study.restrict_training(train, 42)[0].indices == restricted.indices


@pytest.mark.parametrize("change", [
    {"temperatures": []}, {"temperatures": [1, 1.0]}, {"temperatures": [True]},
    {"temperatures": [float("nan")]}, {"temperatures": [0]},
    {"missing_class": {"selection_seed": True, "temperature": 4}},
    {"missing_class": {"selection_seed": -1, "temperature": 4}},
    {"missing_class": {"selection_seed": 42, "temperature": float("inf")}},
    {"missing_class": {"selection_seed": 42, "temperature": 4, "extra": 1}},
    {"typo": 3},
])
def test_invalid_study_stops_before_data_access(setup_study, monkeypatch, change):
    path, cfg, _, _ = setup_study
    cfg.update(change)
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(study, "load_mnist_datasets", lambda **kwargs: pytest.fail("Data accessed"))
    with pytest.raises(ValueError):
        study.run(path)


def test_confusion_counts_true_rows_predicted_columns_and_missing_class_support():
    class FixedModel(torch.nn.Module):
        def forward(self, inputs):
            return torch.nn.functional.one_hot(inputs.long().flatten(), 10).float() * 10

    data = TensorDataset(torch.tensor([[2], [1], [2], [0]]), torch.tensor([2, 2, 1, 0]))
    metrics = study.evaluate_classes(FixedModel(), data, batch_size=3)
    assert metrics["accuracy"] == .5
    assert metrics["examples"] == 4
    assert metrics["confusion_matrix"][2][1] == 1
    assert metrics["confusion_matrix"][1][2] == 1
    assert metrics["per_class"][2] == {"class": 2, "examples": 2, "correct": 1, "accuracy": .5}
    assert metrics["per_class"][9]["accuracy"] is None


def test_end_to_end_study_matches_students_and_limits_both_ce_and_kd_data(setup_study):
    path, _, base, data = setup_study
    threads = torch.get_num_threads()
    group, summary = study.run(path)
    assert torch.get_num_threads() == threads
    assert not summary["formal_result"] and not summary["official_test_evaluated"]
    assert summary["result_classification"] == "debug"
    assert summary["student_initializations_match"] and summary["teacher_frozen_verified"]
    assert [row["method"] for row in summary["results"]] == [
        "full_ce", "kd_t1", "kd_t4", "missing_ce", "missing_kd"]
    assert len({row["initial_state_sha256"] for row in summary["results"]}) == 1
    access = json.loads((group / "data_access.json").read_text())
    assert access["teacher_train_source_indices"] == list(range(40))
    assert access["validation_source_indices"] == list(range(40, 60))
    expected = [i for i in range(40) if int(data.targets[i]) != summary["omitted_class"]]
    assert access["restricted_student_train_source_indices"] == expected
    assert len(expected) == 36
    by_name = {row["method"]: row for row in summary["results"]}
    assert by_name["missing_ce"]["student_data_sha256"] == by_name["missing_kd"]["student_data_sha256"]
    assert by_name["missing_ce"]["training_examples"] == by_name["missing_kd"]["training_examples"] == 36
    assert by_name["full_ce"]["effective_loss"] == {"name": "ce", "ce_weight": 1.0}
    saved_ce = json.loads((group / "missing_ce/resolved_config.json").read_text())
    assert saved_ce["loss"] == {"name": "ce", "ce_weight": 1.0}
    for name in ("kd_t1", "kd_t4", "missing_kd"):
        assert by_name[name]["teacher_checkpoint_sha256"] == summary["teacher_checkpoint_sha256"]
    for row in summary["results"]:
        metrics = json.loads((group / row["method"] / "validation_classes.json").read_text())
        assert sum(sum(values) for values in metrics["confusion_matrix"]) == 20
        assert metrics["accuracy"] == row["best_validation_accuracy"]
        assert metrics["per_class"][summary["omitted_class"]]["examples"] == 2
    with (group / "accuracy.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    baseline = by_name["missing_ce"]["best_validation_accuracy"]
    missing = next(row for row in rows if row["condition"] == "missing_kd")
    assert float(missing["gain_over_matched_ce_pp"]) == pytest.approx(
        100 * (by_name["missing_kd"]["best_validation_accuracy"] - baseline))
    assert json.loads((group / "provenance.json").read_text())["source_sha256"]["experiments/mnist/study.py"]
    assert (group / "per_class.csv").is_file()


def test_teacher_reuse_rechecks_checkpoint_and_data_access(setup_study, monkeypatch):
    path, _, base, data = setup_study
    # Produce baseline metadata using the existing entry point and the same split.
    monkeypatch.setattr(study.pilot, "load_mnist_datasets", study.load_mnist_datasets)
    base_path = load_config(path)["base_config"]
    teacher_group, baseline = study.pilot.run(base_path, methods=["student", "teacher"])
    teacher_seed = base["seed"]
    student_seed = teacher_seed + 1
    base["seed"] = student_seed
    Path(base_path).write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="Teacher baseline seed"):
        study.run(path, teacher_run=teacher_group)
    with pytest.raises(ValueError, match="Teacher baseline seed"):
        study.run(path, teacher_run=teacher_group, teacher_seed=student_seed)

    teacher_config = teacher_group / "teacher/resolved_config.json"
    original_config = teacher_config.read_bytes()
    metadata = json.loads(original_config)
    metadata["seed"] = student_seed
    teacher_config.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Teacher checkpoint seed"):
        study.run(path, teacher_run=teacher_group, teacher_seed=student_seed)
    teacher_config.write_bytes(original_config)

    original = (teacher_group / "data_indices.json").read_bytes()
    new_group, summary = study.run(
        path, teacher_run=teacher_group, teacher_seed=teacher_seed, stages=["missing_class"],
    )
    assert [row["method"] for row in summary["results"]] == ["missing_ce", "missing_kd"]
    assert not (new_group / "teacher").exists()
    assert summary["teacher_run"] == str(teacher_group)
    assert summary["teacher_seed"] == teacher_seed and summary["student_seed"] == student_seed
    assert not summary["single_training_seed"]
    assert summary["student_initializations_match"]
    assert summary["teacher_checkpoint_sha256"] == baseline["results"][1]["checkpoint_sha256"]
    assert summary["results"][0]["initial_state_sha256"] != baseline["results"][0]["initial_state_sha256"]
    kd_config = json.loads((new_group / "missing_kd/resolved_config.json").read_text())
    assert kd_config["teacher_seed"] == teacher_seed and kd_config["seed"] == student_seed
    indices = json.loads(original)
    indices["train_source_indices"] = list(reversed(indices["train_source_indices"]))
    (teacher_group / "data_indices.json").write_text(json.dumps(indices))
    with pytest.raises(ValueError, match="data access"):
        study.run(path, teacher_run=teacher_group, teacher_seed=teacher_seed)
    (teacher_group / "data_indices.json").write_bytes(original)
    checkpoint = summary["teacher"]["checkpoint_path"]
    with open(checkpoint, "ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        study.run(path, teacher_run=teacher_group, teacher_seed=teacher_seed)


def test_formal_base_is_rejected_before_data_access(setup_study, monkeypatch):
    path, _, base, _ = setup_study
    base["purpose"] = "formal"
    Path(load_config(path)["base_config"]).write_text(yaml.safe_dump(base))
    monkeypatch.setattr(study, "load_mnist_datasets", lambda **kwargs: pytest.fail("Data accessed"))
    with pytest.raises(ValueError, match="preliminary"):
        study.run(path)
