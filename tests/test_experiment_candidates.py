"""Protocol pairing and independent 100-class ablation value/gradient checks."""
import copy

import pytest
import torch
from torch.nn import functional as F

from scripts.run_cifar10 import validate_config as validate_cifar10
from scripts.run_cifar100 import validate_config as validate_cifar100
from src.losses.objective import StudentObjective
from src.utils import load_config


@pytest.mark.parametrize("dataset,method", [
    ("cifar10", "ce"), ("cifar10", "kd"), ("cifar100", "tckd"), ("cifar100", "nckd"),
    ("cifar100", "kd_table1"),
])
def test_candidates_are_complete_but_not_approved(dataset, method):
    config = load_config(f"configs/{dataset}/{method}_candidate.yaml")
    validator = validate_cifar10 if dataset == "cifar10" else validate_cifar100
    assert config["status"] == "provisional" and config["purpose"] == "baseline"
    with pytest.raises(ValueError, match="Agree baseline"):
        validator(config)
    # Schema validation only, never approval or a training invocation.
    fixture = copy.deepcopy(config)
    fixture["status"] = "agreed"
    validator(fixture)
    if method != "ce":
        assert config["teacher_checkpoint"] is None and config["teacher_manifest"] is None
        assert config["allow_unvalidated_teacher"] is False


def test_cifar10_ce_and_kd_have_matched_student_protocols():
    ce = load_config("configs/cifar10/ce_candidate.yaml")
    kd = load_config("configs/cifar10/kd_candidate.yaml")
    for key in ("seed", "device", "cpu_threads", "dataset", "model", "training"):
        assert ce[key] == kd[key]
    assert ce["loss"]["ce_weight"] == kd["loss"]["ce_weight"]
    assert ce["output_directory"] != kd["output_directory"]
    assert ce["training"] == {
        "batch_size": 128, "epochs": 200,
        "optimizer": {"name": "sgd", "learning_rate": 0.1, "momentum": 0.9, "weight_decay": 0.0001},
        "scheduler": {"name": "multistep", "milestones": [100, 150], "gamma": 0.1},
    }
    assert kd["loss"] == {"name": "kd", "ce_weight": 1.0, "kd_weight": 1.0,
                          "temperature": 4.0, "warmup_epochs": 0}


def test_cifar100_table1_unit_weights_are_distinct_from_full_dkd():
    baseline = load_config("configs/cifar100/baseline_candidate.yaml")
    full = load_config("configs/cifar100/dkd_reference.yaml")
    assert full["loss"] == {"name": "dkd", "ce_weight": 1.0, "tckd_weight": 1.0,
                            "nckd_weight": 8.0, "temperature": 4.0, "warmup_epochs": 20}
    for method, active, inactive in (("tckd", "tckd_weight", "nckd_weight"),
                                     ("nckd", "nckd_weight", "tckd_weight")):
        config = load_config(f"configs/cifar100/{method}_candidate.yaml")
        for key in ("seed", "device", "cpu_threads", "dataset", "model", "training"):
            assert config[key] == baseline[key]
        assert config["loss"][active] == 1.0
        assert config["loss"][inactive] == 0
        for key in ("ce_weight", "temperature", "warmup_epochs"):
            assert config["loss"][key] == full["loss"][key]
    kd = load_config("configs/cifar100/kd_table1_candidate.yaml")
    for key in ("seed", "device", "cpu_threads", "dataset", "model", "training"):
        assert kd[key] == baseline[key]
    assert kd["loss"] == {"name": "kd", "ce_weight": 1.0, "kd_weight": 1.0,
                          "temperature": 4.0, "warmup_epochs": 20}
    standard_kd = load_config("configs/cifar100/kd_reference.yaml")
    assert standard_kd["loss"]["ce_weight"] == 0.1 and standard_kd["loss"]["kd_weight"] == 0.9


@pytest.mark.parametrize("method", ["tckd", "nckd", "kd_table1"])
@pytest.mark.parametrize("epoch", [1, 10, 20, 40])
def test_100_class_ablation_matches_independent_probability_loss_and_gradient(method, epoch):
    config = load_config(f"configs/cifar100/{method}_candidate.yaml")["loss"]
    rng = torch.Generator().manual_seed(19)
    student = torch.randn(4, 100, generator=rng, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(4, 100, generator=rng, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0, 17, 55, 99])
    temperature = config["temperature"]
    p, q = (student / temperature).softmax(1), (teacher.detach() / temperature).softmax(1)
    mask = F.one_hot(target, 100).bool()
    if method == "tckd":
        p = torch.stack([p[mask], (p * ~mask).sum(1)], dim=1)
        q = torch.stack([q[mask], (q * ~mask).sum(1)], dim=1)
    elif method == "nckd":
        p, q = p[~mask].reshape(4, 99), q[~mask].reshape(4, 99)
        p, q = p / p.sum(1, keepdim=True), q / q.sum(1, keepdim=True)
    distillation = F.kl_div(p.log(), q, reduction="batchmean") * temperature ** 2
    # Independent unit-weight Table 1 objective, not weights copied from the config.
    expected = F.cross_entropy(student, target) + min(epoch / 20, 1.0) * distillation
    objective = StudentObjective(config)
    objective.begin_epoch(epoch)
    actual = objective.distill(student, teacher, target)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    actual_grad, = torch.autograd.grad(actual, student, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, student)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-10)
    assert teacher.grad is None


@pytest.mark.parametrize("method", ["ce", "kd"])
def test_bounded_profile_reuses_data_without_approving_or_mutating_config(monkeypatch, method):
    from scripts import profile_cifar10 as profiler
    from torch.utils.data import TensorDataset

    config = load_config(f"configs/cifar10/{method}_candidate.yaml")
    config["device"] = "cpu"
    config["training"]["batch_size"] = 4
    original = copy.deepcopy(config)

    def data(root, fraction, seed, download, *, preprocessing):
        assert download is False
        return (TensorDataset(torch.zeros(16, 3, 32, 32), torch.arange(16) % 10),
                TensorDataset(torch.zeros(8, 3, 32, 32), torch.arange(8)), {"sha256": "fixture"})

    def tiny_model():
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                   torch.nn.Linear(3, 10))

    monkeypatch.setattr(profiler, "cifar10_training_sets", data)
    monkeypatch.setattr(profiler, "resnet20", tiny_model)
    monkeypatch.setattr(profiler, "resnet56", tiny_model)
    report = profiler.profile(config, "student", steps=2, warmup=1, validation_steps=1)
    assert config == original and config["status"] == "provisional"
    assert len(report["step_seconds"]) == 2 and len(report["validation_step_seconds"]) == 1
    assert report["test_set_used"] is False and report["is_research_result"] is False
    assert report["teacher_source"] == ("untrained_timing_only" if method == "kd" else None)
