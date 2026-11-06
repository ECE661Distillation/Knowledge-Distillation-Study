"""Independent scientific checks for DZH's CE/Table-1 KD/full-DKD comparison."""
import copy

import pytest
import torch
from torch.nn import functional as F

from scripts import run_cifar100 as runner
from src.losses.objective import StudentObjective
from src.utils import load_config


def test_dzh_candidates_pair_training_and_keep_approval_explicit(monkeypatch):
    paths = [f"configs/cifar100/{name}.yaml" for name in
             ("baseline_candidate", "kd_table1_candidate", "dkd_reference")]
    configs = [load_config(path) for path in paths]
    for path, config in zip(paths, configs):
        assert config["status"] == "provisional"
        for key in ("seed", "device", "cpu_threads", "dataset", "model", "training"):
            assert config[key] == configs[0][key]
        fixture = copy.deepcopy(config)
        fixture["status"] = "agreed"  # Schema check only.
        runner.validate_config(fixture)
        monkeypatch.setattr(runner, "cifar100_training_sets", lambda *a: pytest.fail("Opened data"))
        with pytest.raises(ValueError, match="Agree baseline"):
            runner.run(path, "student")
    assert len({c["output_directory"] for c in configs}) == 3
    for config in configs[1:]:
        assert config["teacher_checkpoint"] is None and config["teacher_manifest"] is None
        assert config["allow_unvalidated_teacher"] is False
        assert config["loss"]["ce_weight"] == 1.0
        assert config["loss"]["temperature"] == 4.0
        assert config["loss"]["warmup_epochs"] == 20
    assert configs[1]["loss"]["kd_weight"] == 1.0
    assert configs[2]["loss"]["tckd_weight"] == 1.0
    assert configs[2]["loss"]["nckd_weight"] == 8.0
    legacy = load_config("configs/cifar100/kd_reference.yaml")
    assert legacy["loss"]["ce_weight"] == 0.1 and legacy["loss"]["kd_weight"] == 0.9


@pytest.mark.parametrize("epoch", [1, 10, 20, 21])
def test_full_dkd_value_and_student_gradient_match_independent_probabilities(epoch):
    config = load_config("configs/cifar100/dkd_reference.yaml")["loss"]
    rng = torch.Generator().manual_seed(710)
    student = torch.randn(4, 100, dtype=torch.float64, generator=rng, requires_grad=True)
    teacher = torch.randn(4, 100, dtype=torch.float64, generator=rng, requires_grad=True)
    labels = torch.tensor([0, 19, 65, 99])
    p, q = (student / 4).softmax(1), (teacher.detach() / 4).softmax(1)
    mask = F.one_hot(labels, 100).bool()
    pb = torch.stack((p[mask], p.masked_fill(mask, 0).sum(1)), 1)
    qb = torch.stack((q[mask], q.masked_fill(mask, 0).sum(1)), 1)
    pn, qn = p[~mask].reshape(4, 99), q[~mask].reshape(4, 99)
    pn, qn = pn / pn.sum(1, keepdim=True), qn / qn.sum(1, keepdim=True)
    expected = F.cross_entropy(student, labels) + min(epoch / 20, 1) * 16 * (
        F.kl_div(pb.log(), qb, reduction="batchmean")
        + 8 * F.kl_div(pn.log(), qn, reduction="batchmean"))
    objective = StudentObjective(config)
    objective.begin_epoch(epoch)
    actual = objective.distill(student, teacher, labels)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    actual_gradient, = torch.autograd.grad(actual, student, retain_graph=True)
    expected_gradient, = torch.autograd.grad(expected, student)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-10, atol=1e-12)
    assert teacher.grad is None
