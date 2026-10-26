"""Epoch-boundary training state, separate from the original smoke checkpoint API."""
import os
import random
import tempfile
from pathlib import Path
import torch


def save_training_state(path, model, optimizer, scheduler, generator, **metadata):
    rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        rng["mps"] = torch.mps.get_rng_state()
    state = {"version": 1, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict() if scheduler is not None else None,
             "loader_generator": generator.get_state(), "rng": rng,
             "metadata": metadata}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_state(path, model, optimizer, scheduler, generator, *, expected):
    """Reject config/split/role mismatches before mutating training state.

    Exact replay is tested on CPU with num_workers=0, at epoch boundaries.
    Different devices/PyTorch versions and MPS may not reproduce bit-for-bit.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != 1:
        raise ValueError("Unsupported training checkpoint version")
    metadata = state["metadata"]
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Resume checkpoint has mismatched {key}")
    if (scheduler is None) != (state["scheduler"] is None):
        raise ValueError("Resume scheduler differs")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    generator.set_state(state["loader_generator"])
    random.setstate(state["rng"]["python"])
    torch.set_rng_state(state["rng"]["torch"])
    if "cuda" in state["rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    if "mps" in state["rng"] and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["rng"]["mps"])
    return metadata
