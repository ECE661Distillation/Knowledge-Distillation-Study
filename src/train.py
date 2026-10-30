import math
import torch

def train_epoch(model, loader, optimizer, loss_fn, device="cpu", *, teacher=None):
    """Mean loss. Existing supervised calls are unchanged.

    With teacher, loss_fn(student_logits, teacher_logits, targets) returns a scalar.
    Caller moves both models to device. Teacher is explicitly frozen and put in eval.
    """
    if teacher is model:
        raise ValueError("Teacher and student must be different models")
    if teacher is not None:
        teacher.requires_grad_(False)
        teacher.eval()
    model.train()
    total, count = 0.0, 0
    for batch, (inputs, targets) in enumerate(loader, start=1):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        student_logits = model(inputs)
        if teacher is None:
            loss = loss_fn(student_logits, targets)
        else:
            with torch.no_grad():
                teacher_logits = teacher(inputs)
            loss = loss_fn(student_logits, teacher_logits, targets)
        if loss.ndim != 0:
            raise ValueError("loss_fn must return a scalar")
        loss_value = loss.detach().item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite loss at batch {batch}; optimizer was not stepped")
        loss.backward()
        parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not parameters:
            raise RuntimeError(f"No student gradients at batch {batch}; optimizer was not stepped")
        try:
            # Infinity does not clip finite gradients; only the non-finite guard is enabled.
            torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            raise FloatingPointError(
                f"Non-finite gradient at batch {batch}; optimizer was not stepped"
            ) from error
        optimizer.step()
        total += loss_value * targets.size(0)
        count += targets.size(0)
    if not count:
        raise ValueError("Empty training loader")
    return total / count
