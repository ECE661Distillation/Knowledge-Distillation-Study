import pytest
import torch
from src.losses import StudentObjective, kd_loss, dkd_components


@pytest.mark.parametrize("method", ["kd", "dkd", "tckd", "nckd"])
def test_explicit_objective_weights_and_warmup(method):
    generator = torch.Generator().manual_seed(5)
    student = torch.randn(5, 7, generator=generator, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(5, 7, generator=generator, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4])
    config = {"name": method, "ce_weight": 0.7, "temperature": 4.0, "warmup_epochs": 20}
    if method == "kd":
        config["kd_weight"] = 0.9
    else:
        config.update(tckd_weight=0.0 if method == "nckd" else 1.0,
                      nckd_weight=0.0 if method == "tckd" else 8.0)
    objective = StudentObjective(config)
    objective.begin_epoch(10)
    actual = objective.distill(student, teacher, targets)
    if method == "kd":
        distillation = 0.9 * kd_loss(student, teacher, 4)
    else:
        parts = dkd_components(student, teacher, targets, 4)
        distillation = config["tckd_weight"] * parts["tckd"] + config["nckd_weight"] * parts["nckd"]
    expected = 0.7 * torch.nn.functional.cross_entropy(student, targets) + 0.5 * distillation
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert teacher.grad is None and torch.isfinite(student.grad).all()
    assert objective.report()["total"] == pytest.approx(actual.item())
    objective.begin_epoch(20)
    assert objective.warmup_factor == 1.0
    objective.begin_epoch(40)
    assert objective.warmup_factor == 1.0
    with pytest.raises(ValueError, match="No objective"):
        objective.report()


def test_component_report_is_sample_weighted_not_batch_weighted():
    objective = StudentObjective({"name": "ce", "ce_weight": 1.0})
    first, second = torch.tensor([[2., 0., 0.]]), torch.zeros(3, 3)
    objective.supervised(first, torch.tensor([0]))
    objective.supervised(second, torch.tensor([0, 1, 2]))
    expected = torch.nn.functional.cross_entropy(torch.cat([first, second]), torch.tensor([0, 0, 1, 2]))
    assert objective.report()["ce"] == pytest.approx(expected.item())


@pytest.mark.parametrize("change", [
    {"temperature": 0}, {"ce_weight": 0}, {"kd_weight": None}, {"warmup_epochs": None},
    {"warmup_epochs": -1}, {"kd_weight": float("nan")},
])
def test_invalid_loss_settings_fail_before_training(change):
    config = {"name": "kd", "ce_weight": 0.1, "kd_weight": 0.9, "temperature": 4., "warmup_epochs": 0}
    config.update(change)
    with pytest.raises(ValueError):
        StudentObjective(config)


def test_unused_loss_coefficients_cannot_silently_disappear():
    with pytest.raises(ValueError, match="Unused or unknown"):
        StudentObjective({"name": "ce", "kd_weight": 0.9})
    with pytest.raises(ValueError, match="Unused or unknown"):
        StudentObjective({"name": "kd", "ce_weight": 1., "kd_weight": 1.,
                          "temperature": 4., "warmup_epochs": 0, "tckd_weight": 1.})
