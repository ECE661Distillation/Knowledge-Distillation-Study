"""Synthetic model-only CE check; no dataset download or research training."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.cifar_resnet import resnet20, resnet56
from src.train import train_epoch
from src.evaluate import evaluate
from src.utils import choose_device, seed_everything, save_checkpoint, load_checkpoint


def run(device_name="cpu"):
    device = choose_device(device_name)
    seed_everything(42)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    results = []
    try:
        for name, constructor in (("resnet20", resnet20), ("resnet56", resnet56)):
            model = constructor().to(device)
            generator = torch.Generator().manual_seed(123)
            inputs = torch.randn(8, 3, 32, 32, generator=generator)
            targets = torch.randint(10, (8,), generator=generator)
            loader = DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            loss = train_epoch(model, loader, optimizer, nn.CrossEntropyLoss(), device)
            metrics = evaluate(model, loader, device)
            if not math.isfinite(loss) or not 0 <= metrics["accuracy"] <= 1:
                raise RuntimeError("Synthetic training produced invalid metrics")
            with TemporaryDirectory() as directory:
                path = Path(directory) / "model.pt"
                config = {"architecture": name, "num_classes": 10, "shortcut": "A",
                          "purpose": "synthetic_model_smoke"}
                save_checkpoint(path, model, config)
                restored = constructor().eval()
                if load_checkpoint(path, restored) != config:
                    raise RuntimeError("Checkpoint configuration mismatch")
                for key, value in model.state_dict().items():
                    if not torch.equal(restored.state_dict()[key], value.cpu()):
                        raise RuntimeError(f"Checkpoint state mismatch: {key}")
            results.append({"model": name, "device": str(device),
                            "parameters": sum(p.numel() for p in model.parameters()),
                            "loss": loss, **metrics, "checkpoint_round_trip": True,
                            "purpose": "synthetic_model_smoke"})
    finally:
        torch.set_num_threads(previous_threads)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="cpu")
    run(parser.parse_args().device)
