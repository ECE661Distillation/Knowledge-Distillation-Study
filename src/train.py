import torch

def train_epoch(model, loader, optimizer, loss_fn, device="cpu"):
    """loss_fn(student_logits, targets) returns a scalar; KD adapters may close over teacher outputs later."""
    model.train()
    total, count = 0.0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()
        total += loss.item() * targets.size(0)
        count += targets.size(0)
    if not count:
        raise ValueError("Empty training loader")
    return total / count
