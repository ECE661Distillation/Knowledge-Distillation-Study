"""Bounded real-training-image timing, reusing shared training and evaluation.

No downloads, checkpoint writes, test-set access or research accuracy claims.
KD timing uses an untrained frozen teacher solely to measure forward-pass cost.
"""
import argparse
import copy
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.run_cifar10 import validate_config
from src.data.cifar10 import cifar10_training_sets
from src.evaluate import evaluate
from src.losses.objective import StudentObjective
from src.models.cifar_resnet import resnet20, resnet56
from src.profiling import model_cost
from src.train import train_epoch
from src.utils import choose_device, load_config, seed_everything


def profile(config, role, *, steps=3, warmup=1, validation_steps=2, max_seconds=45):
    if role not in ("teacher", "student"):
        raise ValueError("role must be teacher or student")
    for value, lower, upper in ((steps, 1, 10), (warmup, 1, 3),
                                 (validation_steps, 1, 5), (max_seconds, 1, 60)):
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise ValueError("Use steps 1..10, warmup 1..3, validation steps 1..5, seconds 1..60")
    if config["loss"]["name"] not in ("ce", "kd") or (role == "teacher" and config["loss"]["name"] != "ce"):
        raise ValueError("Profile teacher CE, student CE or student KD")
    # Validate the numerical proposal without approving its baseline status.
    probe = copy.deepcopy(config)
    probe.update(purpose="pilot", pilot={"train_batches": steps, "validation_batches": validation_steps})
    probe["training"]["epochs"] = 1
    validate_config(probe)
    if not 1 <= config["training"]["batch_size"] <= 128:
        raise ValueError("Timing batch size must be in 1..128")
    started = time.perf_counter()

    def check_budget():
        if time.perf_counter() - started >= max_seconds:
            raise TimeoutError("Timing budget reached; no full epoch or checkpoint was requested")

    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    device = choose_device(config["device"])

    def sync():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)

    dataset = config["dataset"]
    train, val, split = cifar10_training_sets(
        dataset["root"], dataset["validation_fraction"], dataset["split_seed"],
        download=False, preprocessing=dataset["preprocessing"],
    )
    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(config["seed"]))
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(config["seed"]))
    model = (resnet20 if role == "teacher" else resnet56)().to(device)
    cost = model_cost(model)
    teacher = None
    if config["loss"]["name"] == "kd":
        with torch.random.fork_rng(devices=[]):
            teacher = resnet20().to(device).eval().requires_grad_(False)
    opt = config["training"]["optimizer"]
    optimizer = torch.optim.SGD(model.parameters(), lr=opt["learning_rate"],
                                momentum=opt["momentum"], weight_decay=opt["weight_decay"])
    objective = StudentObjective(config["loss"])
    loss_fn = objective.distill if teacher is not None else objective.supervised
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    iterator = iter(train_loader)
    timings, losses = [], []
    for step in range(warmup + steps):
        check_budget()
        sync()
        tick = time.perf_counter()
        # Include fetching/transforms, transfer, shared gradient guards and optimizer step.
        batch = next(iterator)
        loss = train_epoch(model, [batch], optimizer, loss_fn, device, teacher=teacher)
        sync()
        elapsed = time.perf_counter() - tick
        check_budget()
        if step >= warmup:
            timings.append(elapsed)
            losses.append(loss)
    iterator = iter(val_loader)
    validation_timings = []
    for _ in range(validation_steps):
        check_budget()
        sync()
        tick = time.perf_counter()
        evaluate(model, [next(iterator)], device)
        sync()
        validation_timings.append(time.perf_counter() - tick)
        check_budget()
    epoch_seconds = (math.ceil(len(train) / batch_size) * statistics.median(timings)
                     + math.ceil(len(val) / batch_size) * statistics.median(validation_timings))
    report = {
        "purpose": "real_image_hardware_profile", "is_research_result": False,
        "test_set_used": False, "teacher_source": "untrained_timing_only" if teacher else None,
        "role": role, "method": config["loss"]["name"], "device": str(device),
        "config": config, "split_sha256": split["sha256"],
        "training_examples": len(train), "validation_examples": len(val),
        "warmup_steps": warmup, "step_seconds": timings, "finite_training_losses": losses,
        "validation_step_seconds": validation_timings,
        "estimated_epoch_seconds_excluding_checkpoints": epoch_seconds,
        "estimated_run_hours_excluding_checkpoints": epoch_seconds * config["training"]["epochs"] / 3600,
        "wall_seconds": time.perf_counter() - started,
        "torch": str(torch.__version__), "python": platform.python_version(),
        "cpu_threads": torch.get_num_threads(), **cost,
        "limitations": "Few batches; excludes checkpoint I/O and sustained thermal effects. "
                       "Untrained KD teacher measures cost only. Budget checked between batches, "
                       "so one in-flight device operation can exceed it.",
    }
    if device.type == "mps":
        report["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
    elif device.type == "cuda":
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=("teacher", "student"), required=True)
    parser.add_argument("--device", help="Explicit timing device override; recorded in output config")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--validation-steps", type=int, default=2)
    parser.add_argument("--max-seconds", type=int, default=45)
    parser.add_argument("--output", required=True, help="New local JSON path under outputs/")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("Choose a new output path; existing reports are not overwritten")
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    try:
        report = profile(config, args.role, steps=args.steps, warmup=args.warmup,
                         validation_steps=args.validation_steps, max_seconds=args.max_seconds)
    except (ValueError, TimeoutError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({key: report[key] for key in (
        "role", "method", "device", "wall_seconds", "step_seconds",
        "estimated_epoch_seconds_excluding_checkpoints", "estimated_run_hours_excluding_checkpoints")}, indent=2))
