"""MNIST-local classical KD adapter; shared src interfaces remain unchanged.

References:
https://arxiv.org/abs/1503.02531 (section 2)
https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.kl_div.html
Convention: (1 - kd_weight) * CE + kd_weight * T**2 * KL(teacher || student).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def classical_kd_terms(student_logits, teacher_logits, labels, temperature, kd_weight):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(kd_weight) or not 0 <= kd_weight <= 1:
        raise ValueError("kd_weight must be between 0 and 1")
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher and student logits must have the same [B, C] shape")
    ce = F.cross_entropy(student_logits, labels)
    teacher_probability = F.softmax(teacher_logits.detach() / temperature, dim=1)
    student_log_probability = F.log_softmax(student_logits / temperature, dim=1)
    kd_scaled = F.kl_div(
        student_log_probability, teacher_probability, reduction="batchmean"
    ) * temperature ** 2
    total = (1 - kd_weight) * ce + kd_weight * kd_scaled
    return total, ce, kd_scaled


class FrozenTeacherAdapter(nn.Module):
    """Supply a pair of logits to the existing trainer's callable loss.

    Evaluate the underlying student directly; this adapter is training-only.
    Construct the optimizer from student.parameters(), never adapter.parameters().
    """
    def __init__(self, student, teacher=None):
        super().__init__()
        self.student = student
        self.teacher = teacher
        if teacher is not None:
            teacher.requires_grad_(False)
            teacher.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def forward(self, inputs):
        student_logits = self.student(inputs)
        teacher_logits = None
        if self.teacher is not None:
            with torch.no_grad():
                teacher_logits = self.teacher(inputs)
        return student_logits, teacher_logits
