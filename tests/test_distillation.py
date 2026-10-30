import pytest
import torch
from torch.nn import functional as F
from src.losses import dkd_components, dkd_loss, kd_loss
from src.train import train_epoch


def logits():
    generator = torch.Generator().manual_seed(11)
    student = torch.randn(4, 7, generator=generator, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(4, 7, generator=generator, dtype=torch.float64, requires_grad=True)
    return student, teacher, torch.tensor([0, 2, 4, 6])


@pytest.mark.parametrize("temperature", [1.0, 4.0, 20.0])
def test_kd_is_exactly_target_plus_teacher_weighted_nontarget(temperature):
    student, teacher, targets = logits()
    terms = dkd_components(student, teacher, targets, temperature, reduction="none")
    probability = (teacher.detach() / temperature).softmax(dim=1)
    target_probability = probability.gather(1, targets[:, None]).squeeze(1)
    classical = F.kl_div(F.log_softmax(student / temperature, dim=1), probability,
                        reduction="none").sum(dim=1) * temperature ** 2
    torch.testing.assert_close(classical, terms["tckd"] + (1 - target_probability) * terms["nckd"],
                               atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(kd_loss(student, teacher, temperature), classical.mean())


def test_dkd_matches_probability_definition_in_value_and_gradient():
    student, teacher, targets = logits()
    temperature, alpha, beta = 4.0, 1.0, 8.0  # Test fixture, not experiment defaults.
    mask = F.one_hot(targets, student.shape[1]).bool()
    p, q = (student / temperature).softmax(1), (teacher.detach() / temperature).softmax(1)
    p_binary = torch.stack([(p * mask).sum(1), (p * ~mask).sum(1)], dim=1)
    q_binary = torch.stack([(q * mask).sum(1), (q * ~mask).sum(1)], dim=1)
    tckd = F.kl_div(p_binary.log(), q_binary, reduction="batchmean") * temperature ** 2
    # Independent probability-based conditional distribution, rather than log-space implementation.
    p_other, q_other = p[~mask].reshape(4, -1), q[~mask].reshape(4, -1)
    p_other, q_other = p_other / p_other.sum(1, keepdim=True), q_other / q_other.sum(1, keepdim=True)
    nckd = F.kl_div(p_other.log(), q_other, reduction="batchmean") * temperature ** 2
    expected = alpha * tckd + beta * nckd
    actual = dkd_loss(student, teacher, targets, alpha=alpha, beta=beta, temperature=temperature)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    actual_gradient, = torch.autograd.grad(actual, student, retain_graph=True)
    expected_gradient, = torch.autograd.grad(expected, student)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-12, rtol=1e-10)


def test_matching_predictions_are_zero_and_components_allow_ablation():
    student, teacher, targets = logits()
    torch.testing.assert_close(kd_loss(student, student.detach(), 4), torch.zeros((), dtype=torch.float64))
    terms = dkd_components(student, teacher, targets, 4)
    for alpha, beta, name in [(1, 0, "tckd"), (0, 1, "nckd")]:
        torch.testing.assert_close(
            dkd_loss(student, teacher, targets, alpha=alpha, beta=beta, temperature=4), terms[name])


def test_extreme_logits_are_finite_and_do_not_backpropagate_to_teacher():
    student = torch.tensor([[10000., -10000., 0.], [-9000., 9000., 0.]], requires_grad=True)
    teacher = torch.tensor([[-10000., 10000., 0.], [9000., -9000., 0.]], requires_grad=True)
    loss = dkd_loss(student, teacher, torch.tensor([0, 1]), alpha=1, beta=8, temperature=4)
    loss = loss + kd_loss(student, teacher, 4)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(student.grad).all() and teacher.grad is None


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan")])
def test_invalid_temperature_is_rejected(temperature):
    student, teacher, targets = logits()
    with pytest.raises(ValueError, match="temperature"):
        kd_loss(student, teacher, temperature)
    with pytest.raises(ValueError, match="temperature"):
        dkd_components(student, teacher, targets, temperature)


def test_teacher_parameters_and_batchnorm_buffers_do_not_change():
    generator = torch.Generator().manual_seed(2)
    inputs = torch.randn(8, 4, generator=generator)
    targets = torch.arange(8) % 3
    student = torch.nn.Linear(4, 3)
    teacher = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    before_teacher = {name: value.clone() for name, value in teacher.state_dict().items()}
    before_student = student.weight.detach().clone()
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)

    def objective(student_logits, teacher_logits, labels):
        return F.cross_entropy(student_logits, labels) + kd_loss(student_logits, teacher_logits, 4)

    train_epoch(student, [(inputs, targets)], optimizer, objective, teacher=teacher)
    assert not teacher.training
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert all(torch.equal(value, teacher.state_dict()[name]) for name, value in before_teacher.items())
    assert not torch.equal(before_student, student.weight)
