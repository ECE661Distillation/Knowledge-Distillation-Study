"""Explicit single-chip TorchTPU support; CPU/MPS/CUDA never auto-switch to TPU."""
import copy
import importlib
import torch


def tpu_initialized():
    backend = getattr(torch, "tpu", None)
    return backend is not None and backend.is_initialized()


def choose_tpu(name):
    try:
        if not hasattr(torch, "tpu"):
            importlib.import_module("torch_tpu")
        device = torch.device(name)
        accelerator = torch.accelerator
        current = accelerator.current_accelerator()
        if device.type != "tpu" or current is None or current.type != "tpu" or not accelerator.is_available():
            raise ValueError("TPU hardware is unavailable")
        if device.index is not None and device.index >= accelerator.device_count():
            raise ValueError("TPU device index is unavailable")
        if device.index is not None:
            accelerator.set_device_index(device.index)
        # TorchTPU defaults to reduced MXU precision even for float32 tensors.
        # Preserve this project's float32 comparison; do not silently enable BF16.
        torch.set_float32_matmul_precision("highest")
        return device
    except (ImportError, AttributeError, RuntimeError, TypeError) as error:
        raise ValueError("TPU requires a compatible TorchTPU/PyTorch installation and TPU VM") from error


def synchronize_tpu():
    torch.accelerator.synchronize()


def get_tpu_rng():
    return torch.accelerator.random.get_rng_state().cpu()


def set_tpu_rng(state):
    if not tpu_initialized():
        raise ValueError("Cannot restore TPU RNG without an initialized TPU")
    torch.tpu.set_rng_state(state.cpu())


def portable_checkpoint(value):
    """Materialize TPU state on CPU, preserving state-dict metadata and inputs."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu() if value.device.type == "tpu" else value
    if isinstance(value, dict):
        result = copy.copy(value)
        for key, item in value.items():
            result[key] = portable_checkpoint(item)
        return result
    if isinstance(value, list):
        return [portable_checkpoint(item) for item in value]
    if isinstance(value, tuple):
        return tuple(portable_checkpoint(item) for item in value)
    return value
