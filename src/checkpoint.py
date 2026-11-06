"""Epoch-boundary training state, separate from the original smoke checkpoint API."""
import random
from pathlib import Path
import torch
from src.utils import atomic_torch_save, sha256_file
from src.accelerator import tpu_initialized, get_tpu_rng, set_tpu_rng


def validate_best_checkpoint(best_checkpoint):
    """Verify a saved best-model reference, including across resumed run directories."""
    if (not isinstance(best_checkpoint, dict)
            or not isinstance(best_checkpoint.get("path"), str)
            or not best_checkpoint["path"]
            or not isinstance(best_checkpoint.get("sha256"), str)
            or not best_checkpoint["sha256"]):
        raise ValueError("Missing best checkpoint path or SHA-256")
    path = Path(best_checkpoint["path"])
    if not path.is_file():
        raise ValueError(f"Best checkpoint does not exist: {path}")
    if sha256_file(path) != best_checkpoint["sha256"]:
        raise ValueError(f"Best checkpoint SHA-256 mismatch: {path}")


def save_training_state(path, model, optimizer, scheduler, generator, **metadata):
    rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        rng["mps"] = torch.mps.get_rng_state()
    if tpu_initialized():
        rng["tpu"] = get_tpu_rng()
    state = {"version": 1, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict() if scheduler is not None else None,
             "loader_generator": generator.get_state(), "rng": rng,
             "metadata": metadata}
    atomic_torch_save(state, path)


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
    if "best_accuracy" in metadata or "best_checkpoint" in metadata:
        validate_best_checkpoint(metadata.get("best_checkpoint"))
    if (scheduler is None) != (state["scheduler"] is None):
        raise ValueError("Resume scheduler differs")
    if "tpu" in state["rng"] and not tpu_initialized():
        raise ValueError("Cannot restore TPU RNG without an initialized TPU")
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
    if "tpu" in state["rng"]:
        set_tpu_rng(state["rng"]["tpu"])
    return metadata
