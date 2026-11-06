from pathlib import Path
import hashlib
import os
import random
import tempfile
import torch
import yaml

def load_config(path):
    with open(path) as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config

def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    from src.accelerator import tpu_initialized
    if tpu_initialized():
        torch.tpu.manual_seed_all(seed)

def choose_device(name="cpu"):
    if name == "tpu" or isinstance(name, str) and name.startswith("tpu:"):
        from src.accelerator import choose_tpu
        return choose_tpu(name)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        device = torch.device(name)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError("Supported devices are cpu, mps, cuda[:index], tpu[:index], or auto") from error
    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError("Supported devices are cpu, mps, cuda and tpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable; select cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; check the GPU and PyTorch installation")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError("CUDA device index is unavailable")
    return device

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def save_checkpoint(path, model, config):
    atomic_torch_save({"model": model.state_dict(), "config": config}, path)

def atomic_torch_save(value, path):
    from src.accelerator import portable_checkpoint
    value = portable_checkpoint(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def load_checkpoint(path, model):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return checkpoint["config"]
