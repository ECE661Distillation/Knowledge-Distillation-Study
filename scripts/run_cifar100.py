"""Shared CIFAR run orchestration; default CLI remains CIFAR-100.

CIFAR-10 uses the same epoch loop through scripts.run_cifar10; dataset/model
selection is explicit and existing CIFAR-100 callers retain their defaults.

No automatic test-set evaluation or cloud resource provisioning.
"""
import argparse
import importlib.metadata
import json
import math
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader
from src.checkpoint import load_training_state, save_training_state, validate_best_checkpoint
from src.data.cifar100 import cifar100_training_sets, save_manifest
from src.evaluate import evaluate
from src.models import resnet8x4, resnet32x4
from src.losses.objective import StudentObjective, validate_loss_config
from src.profiling import model_cost
from src.provenance import training_code_digest
from src.teacher import read_teacher_spec, load_teacher
from src.train import train_epoch
from src.utils import choose_device, load_config, save_checkpoint, seed_everything, sha256_file


def validate_config(config, *, dataset_name="cifar100"):
    """Research settings stay explicit; pilot values are not research defaults."""
    def only(mapping, allowed, name):
        if not isinstance(mapping, dict):
            raise ValueError(f"{name} must be a mapping")
        unknown = set(mapping) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")

    only(config, ("status", "purpose", "seed", "device", "cpu_threads", "dataset", "model",
                  "training", "loss", "output_directory", "pilot", "teacher_checkpoint",
                  "teacher_manifest", "allow_unvalidated_teacher"), "config")
    def integer(value, name, minimum=0):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Set {name} explicitly to an integer >= {minimum}")

    def number(value, name, positive=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
            math.isfinite(value) and (value > 0 if positive else value >= 0)
        ):
            raise ValueError(f"Set a finite {'positive' if positive else 'nonnegative'} {name}")

    if config.get("purpose") not in ("pilot", "development", "baseline"):
        raise ValueError("purpose must be pilot, development or baseline")
    integer(config.get("seed"), "seed")
    integer(config.get("cpu_threads"), "cpu_threads", 1)
    dataset, training = config["dataset"], config["training"]
    if dataset_name not in ("cifar100", "cifar10"):
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    dataset_fields = {"name", "root", "student_fraction", "teacher_fraction", "validation_fraction", "split_seed"}
    only(dataset, dataset_fields | ({"preprocessing"} if dataset_name == "cifar10" else set()), "dataset")
    only(training, ("batch_size", "epochs", "optimizer", "scheduler"), "training")
    if dataset["name"] != dataset_name:
        raise ValueError(f"This runner expects {dataset_name}")
    validate_loss_config(config["loss"])
    if dataset_name == "cifar10":
        from src.data.cifar10 import validate_preprocessing
        validate_preprocessing(dataset["preprocessing"])
        if config["loss"]["name"] not in ("ce", "kd"):
            raise ValueError("Reverse KD currently supports ce and kd only")
    fraction = dataset["validation_fraction"]
    number(fraction, "dataset.validation_fraction", positive=True)
    if fraction >= 1:
        raise ValueError("validation_fraction must be < 1")
    integer(dataset["split_seed"], "dataset.split_seed")
    for field in ("student_fraction", "teacher_fraction"):
        number(dataset[field], f"dataset.{field}", positive=True)
    if dataset["student_fraction"] != 1.0 or dataset["teacher_fraction"] != 1.0:
        raise ValueError("Reduced-data runs are not implemented by the baseline runner")
    architectures = ({"teacher": "resnet32x4", "student": "resnet8x4"}
                     if dataset_name == "cifar100" else {"teacher": "resnet20", "student": "resnet56"})
    if config["model"] != architectures:
        raise ValueError("Expected agreed teacher/student architecture names")
    if "allow_unvalidated_teacher" in config and not isinstance(config["allow_unvalidated_teacher"], bool):
        raise ValueError("allow_unvalidated_teacher must be a boolean")
    if config["purpose"] == "baseline" and config.get("allow_unvalidated_teacher"):
        raise ValueError("Research baselines cannot allow an unvalidated teacher")
    integer(training["batch_size"], "training.batch_size", 1)
    integer(training["epochs"], "training.epochs", 1)
    optimizer = training["optimizer"]
    only(optimizer, ("name", "learning_rate", "weight_decay", "momentum"), "optimizer")
    if optimizer["name"] != "sgd":
        raise ValueError("Only SGD is currently supported")
    number(optimizer["learning_rate"], "learning_rate", positive=True)
    number(optimizer["weight_decay"], "weight_decay")
    number(optimizer["momentum"], "momentum")
    scheduler = training["scheduler"]
    only(scheduler, ("name", "milestones", "gamma"), "scheduler")
    if scheduler["name"] not in ("none", "multistep"):
        raise ValueError("scheduler must be none or multistep")
    only(scheduler, ("name", "milestones", "gamma") if scheduler["name"] == "multistep" else ("name",), "scheduler")
    if scheduler["name"] == "multistep":
        if not isinstance(scheduler["milestones"], list):
            raise ValueError("milestones must be an explicit list")
        for value in scheduler["milestones"]:
            integer(value, "scheduler milestone", 1)
        number(scheduler["gamma"], "scheduler.gamma", positive=True)
    if config["purpose"] == "pilot":
        if training["epochs"] != 1:
            raise ValueError("Pilot runs are limited to one epoch")
        only(config["pilot"], ("train_batches", "validation_batches"), "pilot")
        for name in ("train_batches", "validation_batches"):
            integer(config["pilot"][name], f"pilot.{name}", 1)
    elif config["purpose"] == "development":
        if training["epochs"] > 5:
            raise ValueError("Development checks are limited to five complete epochs")
    elif config.get("status") != "agreed":
        raise ValueError("Agree baseline settings with the team and set status: agreed")


def _git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "tpu":
        from src.accelerator import synchronize_tpu
        synchronize_tpu()


def run(config_path, role, *, download=False, resume=None, stop_after_epoch=None, dataset_name="cifar100"):
    config = load_config(config_path)
    validate_config(config, dataset_name=dataset_name)
    if role not in ("teacher", "student"):
        raise ValueError("role must be teacher or student")
    method = config["loss"]["name"]
    if role == "teacher" and method != "ce":
        raise ValueError("Teacher source runs must use CE")
    if resume and config["purpose"] == "pilot":
        raise ValueError("Pilot runs cannot be resumed")
    if stop_after_epoch is not None and (
        isinstance(stop_after_epoch, bool) or not isinstance(stop_after_epoch, int)
        or not 1 <= stop_after_epoch <= config["training"]["epochs"]
    ):
        raise ValueError("stop_after_epoch must lie within the configured epoch range")
    torch.set_num_threads(config["cpu_threads"])
    device = choose_device(config["device"])
    # Crash early if unavailable or unsupported; no silent device fallback.
    torch.zeros(1, device=device)
    seed_everything(config["seed"])
    if dataset_name == "cifar10":
        from src.models.cifar_resnet import resnet20, resnet56
        from src.data.cifar10 import cifar10_training_sets
        teacher_factory, student_factory = resnet20, resnet56
        teacher_options = {"dataset": "cifar10", "architecture": "resnet20", "num_classes": 10}
    else:
        teacher_factory, student_factory = resnet32x4, resnet8x4
        teacher_options = {}
    teacher_spec = read_teacher_spec(config, **teacher_options) if method != "ce" else None
    dataset = config["dataset"]
    if dataset_name == "cifar10":
        training_set, validation_set, manifest = cifar10_training_sets(
            dataset["root"], dataset["validation_fraction"], dataset["split_seed"], download,
            preprocessing=dataset["preprocessing"],
        )
    else:
        training_set, validation_set, manifest = cifar100_training_sets(
            dataset["root"], dataset["validation_fraction"], dataset["split_seed"], download
        )
    split_path = Path(dataset["root"]) / "splits" / f"{manifest['sha256']}.json"
    save_manifest(split_path, manifest)
    generator = torch.Generator().manual_seed(config["seed"])
    # num_workers=0 makes CPU augmentation/shuffle RNG replay testable across resumes.
    train_loader = DataLoader(training_set, batch_size=config["training"]["batch_size"],
                              shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(validation_set, batch_size=config["training"]["batch_size"],
                            shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(config["seed"]))
    factory = teacher_factory if role == "teacher" else student_factory
    model = factory().to(device)
    cost = model_cost(model)
    teacher = (load_teacher(teacher_spec, manifest, device, len(validation_set), model_factory=teacher_factory)
               if teacher_spec else None)
    objective = StudentObjective(config["loss"])
    training = config["training"]
    optimizer_config = training["optimizer"]
    optimizer = torch.optim.SGD(
        model.parameters(), lr=optimizer_config["learning_rate"],
        momentum=optimizer_config["momentum"], weight_decay=optimizer_config["weight_decay"],
    )
    schedule = training["scheduler"]
    scheduler = None if schedule["name"] == "none" else torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=schedule["milestones"], gamma=schedule["gamma"]
    )
    identity = {"config": config, "role": role, "split_sha256": manifest["sha256"],
                "training_code_sha256": (training_code_digest() if dataset_name == "cifar100"
                                         else training_code_digest(dataset_name))}
    if teacher_spec:
        identity.update(teacher_sha256=teacher_spec["sha256"],
                        teacher_manifest_sha256=teacher_spec["manifest_sha256"])
    start_epoch, best_accuracy, best_origin = 0, -1.0, None
    if resume:
        previous = load_training_state(resume, model, optimizer, scheduler, generator,
                                       expected=identity)
        start_epoch, best_accuracy = previous["epoch"], previous["best_accuracy"]
        best_origin = previous["best_checkpoint"]
        if start_epoch >= training["epochs"]:
            raise ValueError("Checkpoint has already completed the configured epochs")
    end_epoch = stop_after_epoch if stop_after_epoch is not None else training["epochs"]
    if end_epoch <= start_epoch:
        raise ValueError("stop_after_epoch must be later than the resumed epoch")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{dataset_name}-{role}-{method}-{config['purpose']}-s{config['seed']}-{stamp}"
    output = Path(config["output_directory"]) / run_id
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "run_id": run_id, "role": role, "purpose": config["purpose"],
        "is_research_result": config["purpose"] == "baseline", "device": str(device),
        "python": platform.python_version(), "torch": str(torch.__version__),
        "platform": platform.platform(), "cpu_threads": torch.get_num_threads(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "git_status": _git("status", "--porcelain"),
        "training_code_sha256": identity["training_code_sha256"],
        "split_sha256": manifest["sha256"], "split_path": str(split_path),
        **cost,
        "training_examples_available": len(training_set),
        "validation_examples_available": len(validation_set),
        "test_set_used": False, "start_epoch": start_epoch,
        "resume_path": str(resume) if resume else None,
        "resume_sha256": sha256_file(resume) if resume else None,
        "teacher_sha256": teacher_spec["sha256"] if teacher_spec else None,
        "teacher_manifest_sha256": teacher_spec["manifest_sha256"] if teacher_spec else None,
        "stop_after_epoch": stop_after_epoch,
        "single_device_training": True,
    }
    if device.type == "cuda":
        metadata.update(cuda_device_name=torch.cuda.get_device_name(device),
                        cuda_device_count=torch.cuda.device_count(),
                        cuda_runtime=torch.version.cuda)
    elif device.type == "tpu":
        metadata.update(tpu_backend="TorchTPU", tpu_version=importlib.metadata.version("torch_tpu"),
                        float32_matmul_precision=torch.get_float32_matmul_precision(),
                        automatic_mixed_precision=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    (output / "environment.txt").write_text("\n".join(packages) + "\n")
    save_manifest(output / "split.json", manifest)
    if teacher_spec:
        (output / "teacher_manifest_used.json").write_text(json.dumps(teacher_spec["manifest"], indent=2))
    if config["purpose"] == "pilot":
        print("PILOT ONLY: truncated training/validation; metrics are not research results.", flush=True)
    elif config["purpose"] == "development":
        print("DEVELOPMENT ONLY: at most five full epochs; not a formal research result.", flush=True)
    for epoch in range(start_epoch + 1, end_epoch + 1):
        epoch_started = time.perf_counter()
        objective.begin_epoch(epoch)
        train_batches, val_batches = train_loader, val_loader
        examples = len(training_set)
        if config["purpose"] == "pilot":
            train_batches = islice(train_loader, config["pilot"]["train_batches"])
            val_batches = islice(val_loader, config["pilot"]["validation_batches"])
            examples = min(examples, config["pilot"]["train_batches"] * training["batch_size"])
        learning_rate = optimizer.param_groups[0]["lr"]
        _synchronize(device)
        started = time.perf_counter()
        callback = objective.distill if teacher is not None else objective.supervised
        loss = train_epoch(model, train_batches, optimizer, callback, device, teacher=teacher)
        _synchronize(device)
        train_seconds = time.perf_counter() - started
        metrics = evaluate(model, val_batches, device)
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite training loss; do not use this run")
        if scheduler is not None:
            scheduler.step()
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_path = output / "best.pt"
            save_checkpoint(best_path, model, config)
            best_origin = {"path": str(best_path.resolve()), "sha256": sha256_file(best_path),
                           "epoch": epoch, "validation_accuracy": metrics["accuracy"],
                           "validation_cross_entropy": metrics["cross_entropy"],
                           "validation_examples": metrics["examples"]}
        save_training_state(output / "last.pt", model, optimizer, scheduler, generator,
                            **identity, epoch=epoch, best_accuracy=best_accuracy,
                            best_checkpoint=best_origin,
                            source={"git_commit": metadata["git_commit"],
                                    "git_status": metadata["git_status"], "device": str(device),
                                    "torch": str(torch.__version__), "run_id": run_id})
        if role == "teacher":
            validate_best_checkpoint(best_origin)
            teacher_manifest = {
                "version": 1, "role": "teacher", "architecture": config["model"]["teacher"],
                "dataset": dataset_name, "num_classes": 100 if dataset_name == "cifar100" else 10, "config": config,
                "purpose": config["purpose"], "split_sha256": manifest["sha256"],
                "checkpoint_path": best_origin["path"], "checkpoint_sha256": best_origin["sha256"],
                "best_epoch": best_origin["epoch"], "completed_epochs": epoch,
                "training_complete": epoch == training["epochs"],
                "validation_accuracy": best_accuracy,
                "validation_cross_entropy": best_origin.get("validation_cross_entropy"),
                "validation_examples": best_origin.get("validation_examples"),
                "source": {"git_commit": metadata["git_commit"], "run_id": run_id},
            }
            (output / "teacher_manifest.json").write_text(json.dumps(teacher_manifest, indent=2))
        row = {"epoch": epoch, "loss": loss, "validation_accuracy": metrics["accuracy"],
               "validation_examples": metrics["examples"], "training_examples": examples,
               "validation_cross_entropy": metrics["cross_entropy"],
               "loss_components": objective.report(),
               "distillation_warmup_factor": objective.warmup_factor,
               "train_seconds": train_seconds, "examples_per_second": examples / train_seconds,
               "epoch_seconds": time.perf_counter() - epoch_started,
               "learning_rate": learning_rate, "purpose": config["purpose"]}
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row["process_peak_rss_bytes"] = peak_rss if sys.platform == "darwin" else peak_rss * 1024
        if device.type == "mps":
            row["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        elif device.type == "cuda":
            row["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    summary = {"run_id": run_id, "purpose": config["purpose"], "best_accuracy": best_accuracy,
               "best_checkpoint": best_origin, "output_directory": str(output),
               "completed_epochs": end_epoch, "planned_epochs": training["epochs"],
               "status": "complete" if end_epoch == training["epochs"] else "stopped_at_epoch_boundary"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=("teacher", "student"), required=True)
    parser.add_argument("--download", action="store_true", help="Explicitly download CIFAR-100")
    parser.add_argument("--resume", help="Epoch-boundary last.pt; config must match exactly")
    parser.add_argument("--stop-after-epoch", type=int, help="Cleanly stop at an epoch boundary; keeps config unchanged")
    args = parser.parse_args()
    try:
        run(args.config, args.role, download=args.download, resume=args.resume,
            stop_after_epoch=args.stop_after_epoch)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
