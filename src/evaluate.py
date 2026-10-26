import math
import torch

@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    correct, count, loss_sum = 0, 0, 0.0
    for batch, (inputs, targets) in enumerate(loader, start=1):
        logits = model(inputs.to(device))
        loss = torch.nn.functional.cross_entropy(
            logits, targets.to(device), reduction="sum"
        ).item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss at batch {batch}")
        prediction = logits.argmax(dim=1).cpu()
        correct += (prediction == targets.cpu()).sum().item()
        count += targets.size(0)
        loss_sum += loss
    if not count:
        raise ValueError("Empty evaluation loader")
    return {"accuracy": correct / count, "examples": count, "cross_entropy": loss_sum / count}
