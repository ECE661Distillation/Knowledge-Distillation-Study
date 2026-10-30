"""MNIST conventions verified through the shared KD/objective/training APIs."""
import pytest
import torch
from torch.nn import functional as F

from experiments.mnist.run import _validate
from src.losses.kd import kd_loss
from src.losses.objective import StudentObjective
from src.models.mlp import MNISTStudent, MNISTTeacher
from src.train import train_epoch
from src.utils import load_config


def test_mnist_shared_objective_matches_explicit_kl_and_detaches_teacher():
    student = torch.tensor([[1., -1., 0.], [2., 0., 1.]], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([[0., 2., -1.], [-1., 0., 2.]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([1, 2])
    config = load_config("configs/mnist/pilot.yaml")["loss"]
    objective = StudentObjective(config)
    total = objective.distill(student, teacher, labels)
    p = (teacher.detach() / config["temperature"]).softmax(1)
    log_q = (student / config["temperature"]).log_softmax(1)
    expected_kd = (p * (p.log() - log_q)).sum(1).mean() * config["temperature"]**2
    ce = F.cross_entropy(student, labels)
    torch.testing.assert_close(kd_loss(student, teacher, config["temperature"]), expected_kd, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(total, config["ce_weight"]*ce + config["kd_weight"]*expected_kd)
    assert objective.report()["kd"] == pytest.approx(float(expected_kd.detach()))
    total.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_matching_logits_have_zero_shared_kl():
    logits = torch.tensor([[1., 0., -2.], [0., 3., 1.]], dtype=torch.float64)
    assert abs(float(kd_loss(logits, logits, 4.))) < 1e-12


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_invalid_temperature_rejected_by_shared_kd(temperature):
    with pytest.raises(ValueError, match="temperature"):
        kd_loss(torch.zeros(2, 10), torch.zeros(2, 10), temperature)


def test_shared_training_interface_updates_only_the_mnist_student():
    torch.manual_seed(42)
    student, teacher = MNISTStudent(), MNISTTeacher(.5)
    initial_teacher = [p.detach().clone() for p in teacher.parameters()]
    initial_student = [p.detach().clone() for p in student.parameters()]
    optimizer = torch.optim.Adam(student.parameters(), lr=.001)
    objective = StudentObjective(load_config("configs/mnist/pilot.yaml")["loss"])
    inputs = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 3, 6, 9])
    loss = train_epoch(student, [(inputs, labels)], optimizer, objective.distill, teacher=teacher)
    assert torch.isfinite(torch.tensor(loss))
    assert not teacher.training
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert all(torch.equal(old, new) for old, new in zip(initial_teacher, teacher.parameters()))
    assert any(not torch.equal(old, new) for old, new in zip(initial_student, student.parameters()))


def test_debug_runner_rejects_formal_runs_or_large_debug_jobs():
    config = load_config("configs/mnist/debug.yaml")
    _validate(config)
    config["purpose"] = "formal"
    with pytest.raises(ValueError, match="preliminary"):
        _validate(config)
    config["purpose"] = "debug"
    config["training"]["epochs"] = 10
    with pytest.raises(ValueError, match="two epochs"):
        _validate(config)
