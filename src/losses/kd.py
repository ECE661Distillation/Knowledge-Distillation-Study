"""T² KL(teacher || student), averaged over examples (not classes).

Reference: MDistiller distillers/KD.py; see docs/cifar100_week1.md.
CE and coefficient conventions remain explicit at the call site.
"""
import math
from torch.nn import functional as F


def _validate_logits(student, teacher, temperature):
    if student.ndim != 2 or student.shape != teacher.shape or (
        student.shape[0] == 0 or student.shape[1] < 2
    ):
        raise ValueError("Expected matching nonempty [batch, classes>=2] logits")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")


def kd_loss(student_logits, teacher_logits, temperature):
    _validate_logits(student_logits, teacher_logits, temperature)
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.log_softmax(teacher_logits.detach() / temperature, dim=1),
        log_target=True, reduction="batchmean",
    ) * temperature ** 2
