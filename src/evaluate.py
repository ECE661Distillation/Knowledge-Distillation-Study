import torch

@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    correct, count = 0, 0
    for inputs, targets in loader:
        prediction = model(inputs.to(device)).argmax(dim=1).cpu()
        correct += (prediction == targets.cpu()).sum().item()
        count += targets.size(0)
    if not count:
        raise ValueError("Empty evaluation loader")
    return {"accuracy": correct / count, "examples": count}
