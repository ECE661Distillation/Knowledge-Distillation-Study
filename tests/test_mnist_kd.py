"""Reference math and frozen-teacher behavior; no data downloads."""
import pytest
import torch
from torch.nn import functional as F
from experiments.mnist.kd import classical_kd_terms, FrozenTeacherAdapter
from experiments.mnist.run import _validate
from src.models.mlp import MNISTStudent, MNISTTeacher
from src.train import train_epoch
from src.utils import load_config


def test_kd_matches_explicit_kl_and_detaches_teacher():
    student = torch.tensor([[1., -1., 0.], [2., 0., 1.]], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([[0., 2., -1.], [-1., 0., 2.]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([1, 2])
    temperature, weight = 4., 0.5
    total, ce, scaled = classical_kd_terms(student, teacher, labels, temperature, weight)
    p = (teacher.detach() / temperature).softmax(1)
    log_q = (student / temperature).log_softmax(1)
    explicit = (p * (p.log() - log_q)).sum(1).mean() * temperature**2
    torch.testing.assert_close(scaled, explicit, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ce, F.cross_entropy(student, labels))
    torch.testing.assert_close(total, (1-weight)*ce + weight*explicit)
    total.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_equal_logits_have_zero_kl():
    logits = torch.tensor([[1., 0., -2.], [0., 3., 1.]], dtype=torch.float64)
    _, _, scaled = classical_kd_terms(logits, logits, torch.tensor([0, 1]), 4., 0.5)
    assert abs(float(scaled)) < 1e-12


@pytest.mark.parametrize("temperature,weight", [(0, .5), (float("nan"), .5), (4., -1), (4., 2)])
def test_invalid_kd_settings_rejected(temperature, weight):
    with pytest.raises(ValueError):
        classical_kd_terms(torch.zeros(2, 10), torch.zeros(2, 10),
                           torch.tensor([0, 1]), temperature, weight)


def test_existing_trainer_updates_only_student_and_keeps_teacher_eval():
    torch.manual_seed(42)
    student, teacher = MNISTStudent(), MNISTTeacher(.5)
    initial_teacher = [p.detach().clone() for p in teacher.parameters()]
    initial_student = [p.detach().clone() for p in student.parameters()]
    adapter = FrozenTeacherAdapter(student, teacher)
    optimizer = torch.optim.Adam(student.parameters(), lr=.001)
    inputs = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 3, 6, 9])
    loss = train_epoch(
        adapter, [(inputs, labels)], optimizer,
        lambda pair, targets: classical_kd_terms(pair[0], pair[1], targets, 4., .5)[0],
    )
    assert torch.isfinite(torch.tensor(loss))
    assert not teacher.training
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert all(torch.equal(old, new) for old, new in zip(initial_teacher, teacher.parameters()))
    assert any(not torch.equal(old, new) for old, new in zip(initial_student, student.parameters()))


def test_debug_runner_rejects_formal_runs_or_large_debug_jobs():
    config = load_config("configs/mnist/debug.yaml")
    _validate(config)
    config["purpose"] = "research"
    with pytest.raises(ValueError, match="debug CPU"):
        _validate(config)
    config["purpose"] = "debug"
    config["training"]["epochs"] = 10
    with pytest.raises(ValueError, match="two epochs"):
        _validate(config)
