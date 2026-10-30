"""Bounded synthetic SGD timing; a compute-only estimate, never an accuracy run."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path
import torch
from src.models import resnet8x4, resnet32x4
from src.profiling import model_cost
from src.utils import choose_device, seed_everything


def profile(role, batch_size, steps, warmup, device_name, cpu_threads):
    if role not in ("teacher", "student"):
        raise ValueError("role must be teacher or student")
    if not (1 <= batch_size <= 64 and 1 <= steps <= 20 and 1 <= warmup <= 5 and cpu_threads > 0):
        raise ValueError("Use batch 1..64, steps 1..20, warmup 1..5 and positive CPU threads")
    seed_everything(42)  # Hardware probe only, not a selected research seed.
    torch.set_num_threads(cpu_threads)
    device = choose_device(device_name)
    model = (resnet32x4() if role == "teacher" else resnet8x4()).to(device)
    cost = model_cost(model)
    inputs = torch.randn(batch_size, 3, 32, 32, device=device)
    labels = torch.arange(batch_size, device=device) % 100
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def synchronize():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)

    timings = []
    model.train()
    for step in range(warmup + steps):
        synchronize()
        started = time.perf_counter()
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(inputs), labels)
        loss.backward()
        optimizer.step()
        synchronize()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite synthetic loss")
        if step >= warmup:
            timings.append(time.perf_counter() - started)
    report = {
        "purpose": "synthetic_hardware_profile", "is_research_result": False,
        "role": role, "device": str(device), "batch_size": batch_size,
        "warmup_steps": warmup, "timed_steps": steps, "step_seconds": timings,
        "median_step_seconds": statistics.median(timings),
        "examples_per_second": batch_size / statistics.median(timings),
        "torch": str(torch.__version__), "python": platform.python_version(),
        "platform": platform.platform(), "cpu_threads": torch.get_num_threads(), **cost,
        "limitations": "Synthetic data; excludes loading, validation, checkpoints and sustained thermal effects",
    }
    if device.type == "mps":
        report["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
    elif device.type == "cuda":
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("teacher", "student"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output", required=True, help="New JSON path, normally under outputs/")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("Choose a new output path; an existing profile will not be overwritten")
    report = profile(args.role, args.batch_size, args.steps, args.warmup, args.device, args.cpu_threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
