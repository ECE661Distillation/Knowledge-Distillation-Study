import argparse
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.models import MLP
from src.train import train_epoch
from src.evaluate import evaluate
from src.utils import load_config, seed_everything, save_checkpoint, load_checkpoint

def run(config_path="configs/smoke.yaml"):
    config = load_config(config_path)
    seed_everything(config["seed"])
    model = MLP(**config["model"])
    loader = DataLoader(TensorDataset(torch.randn(16, 4), torch.randint(0, 3, (16,))), batch_size=8)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    loss = train_epoch(model, loader, optimizer, torch.nn.CrossEntropyLoss())
    metrics = evaluate(model, loader)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.pt"
        save_checkpoint(path, model, config)
        restored = MLP(**config["model"])
        assert load_checkpoint(path, restored) == config
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
    print({"loss": loss, **metrics})
    return loss, metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    run(parser.parse_args().config)
