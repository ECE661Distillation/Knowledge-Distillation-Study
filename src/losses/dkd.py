"""Exact target/non-target decomposition, with stable log-space aggregation.

Reference: Zhao et al., CVPR 2022 and MDistiller distillers/DKD.py.
We remove target logits for NCKD instead of subtracting a finite masking constant.
Temperature scaling and batch reduction match the reference. No implicit CE/warmup.
"""
import math
import torch
from torch.nn import functional as F
from .kd import _validate_logits


def dkd_components(student_logits, teacher_logits, targets, temperature, reduction="mean"):
    """Return {'tckd', 'nckd'}, each T²-scaled; reduction is mean or none.

    With per-example outputs, classical KD equals
    TCKD + (1 - teacher_target_probability) * NCKD.
    """
    _validate_logits(student_logits, teacher_logits, temperature)
    if targets.shape != (student_logits.shape[0],) or targets.dtype != torch.long:
        raise ValueError("targets must be a [batch] tensor with dtype torch.long")
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be mean or none")
    mask = F.one_hot(targets, student_logits.shape[1]).bool()
    batch = targets.shape[0]
    student = student_logits / temperature
    teacher = teacher_logits.detach() / temperature
    student_other = student[~mask].reshape(batch, -1)
    teacher_other = teacher[~mask].reshape(batch, -1)
    student_binary = torch.stack([
        student.gather(1, targets[:, None]).squeeze(1),
        student_other.logsumexp(dim=1),
    ], dim=1)
    teacher_binary = torch.stack([
        teacher.gather(1, targets[:, None]).squeeze(1),
        teacher_other.logsumexp(dim=1),
    ], dim=1)

    def term(student_values, teacher_values):
        values = F.kl_div(
            F.log_softmax(student_values, dim=1),
            F.log_softmax(teacher_values, dim=1),
            reduction="none", log_target=True,
        ).sum(dim=1) * temperature ** 2
        return values.mean() if reduction == "mean" else values

    return {"tckd": term(student_binary, teacher_binary),
            "nckd": term(student_other, teacher_other)}


def dkd_loss(student_logits, teacher_logits, targets, *, alpha, beta, temperature):
    """alpha*TCKD + beta*NCKD only; zero weights permit component ablations."""
    if any(not math.isfinite(weight) or weight < 0 for weight in (alpha, beta)):
        raise ValueError("alpha and beta must be finite and nonnegative")
    components = dkd_components(student_logits, teacher_logits, targets, temperature)
    return alpha * components["tckd"] + beta * components["nckd"]
