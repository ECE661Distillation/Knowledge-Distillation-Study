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
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        student_logits = model(inputs)
        if teacher is None:
            loss = loss_fn(student_logits, targets)
        else:
            with torch.no_grad():
                teacher_logits = teacher(inputs)
            loss = loss_fn(student_logits, teacher_logits, targets)
        loss.backward()
        optimizer.step()
        total += loss.item() * targets.size(0)
        count += targets.size(0)
    if not count:
        raise ValueError("Empty training loader")
    return total / count
