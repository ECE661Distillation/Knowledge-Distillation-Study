"""Bounded real-image integration checks, never a formal accuracy experiment.

Download must be explicitly enabled. Pilot CE/KD use two batches. CPU resume
check uses two training images per class and never opens the official test set.
"""
import argparse
import copy
import json
import math
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from scripts.run_cifar10 import run
from src.checkpoint import load_training_state, save_training_state
from src.data.cifar10 import cifar10_training_sets
from src.models.cifar_resnet import resnet56
from src.provenance import training_code_digest
from src.teacher import read_teacher_spec
from src.train import train_epoch
from src.utils import load_config, seed_everything, sha256_file


def _equal_nested(actual, expected):
    if isinstance(expected, torch.Tensor):
        return torch.equal(actual, expected)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_equal_nested(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(_equal_nested(a, b) for a, b in zip(actual, expected))
    return actual == expected


def check_cpu_resume(config, output):
    """Replay an epoch on real augmented images using the shared checkpoint API."""
    settings = config["dataset"]
    training, _, manifest = cifar10_training_sets(
        settings["root"], settings["validation_fraction"], settings["split_seed"],
        preprocessing=settings["preprocessing"],
    )
    groups = {}
    for index in training.indices:
        groups.setdefault(training.dataset.targets[index], []).append(index)
    selection_rng = random.Random(123)
    indices = [index for label in sorted(groups) for index in selection_rng.sample(groups[label], 2)]
    if len(indices) != 20 or set(indices) & set(manifest["validation_indices"]):
        raise RuntimeError("Invalid real-image resume subset")
    data = Subset(training.dataset, indices)
    seed_everything(42)
    model = resnet56()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [1], gamma=0.1)
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(data, batch_size=4, shuffle=True, generator=generator, num_workers=0)
    objective = torch.nn.CrossEntropyLoss()
    loss_epoch1 = train_epoch(model, loader, optimizer, objective)
    scheduler.step()
    identity = {"purpose": "real_image_cpu_resume_check", "split_sha256": manifest["sha256"],
                "source_indices": indices, "training_code_sha256": training_code_digest("cifar10")}
    checkpoint = output / "resume-epoch1.pt"
    save_training_state(checkpoint, model, optimizer, scheduler, generator, **identity, epoch=1)
    expected_loss = train_epoch(model, loader, optimizer, objective)
    scheduler.step()
    uninterrupted = output / "resume-continuous-epoch2.pt"
    save_training_state(uninterrupted, model, optimizer, scheduler, generator, **identity, epoch=2)
    restored = resnet56()
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.01, momentum=0.9)
    restored_scheduler = torch.optim.lr_scheduler.MultiStepLR(restored_optimizer, [1], gamma=0.1)
    restored_generator = torch.Generator()
    metadata = load_training_state(checkpoint, restored, restored_optimizer, restored_scheduler,
                                   restored_generator, expected=identity)
    restored_loader = DataLoader(data, batch_size=4, shuffle=True, generator=restored_generator, num_workers=0)
    actual_loss = train_epoch(restored, restored_loader, restored_optimizer, objective)
    restored_scheduler.step()
    resumed = output / "resume-restored-epoch2.pt"
    save_training_state(resumed, restored, restored_optimizer, restored_scheduler, restored_generator,
                        **identity, epoch=2)
    reference = torch.load(uninterrupted, weights_only=True)
    actual = torch.load(resumed, weights_only=True)
    checked = ("model", "optimizer", "scheduler", "loader_generator", "rng")
    matches = {key: _equal_nested(actual[key], reference[key]) for key in checked}
    if not (metadata["epoch"] == 1 and actual_loss == expected_loss and all(matches.values())):
        raise RuntimeError(f"CPU resume mismatch: {matches}")
    if not all(math.isfinite(value) for value in (loss_epoch1, expected_loss, actual_loss)):
        raise RuntimeError("Non-finite real-image resume loss")
    return {"device": "cpu", "examples_per_epoch": len(indices), "examples_per_class": 2,
            "source_indices": indices, "split_sha256": manifest["sha256"],
            "epoch1_loss": loss_epoch1, "continuous_epoch2_loss": expected_loss,
            "restored_epoch2_loss": actual_loss, "exact_match": matches,
            "checkpoint_path": str(checkpoint), "scope": "20-image checkpoint API check, not full-run research resume"}


def check(*, download=False):
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        raise ValueError("Run from the repository root")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path("outputs") / f"cifar10-real-check-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    config = load_config("configs/cifar10/ce_pilot.yaml")
    # Require the deliberately bounded checked-in fixture, never accept arbitrary full-run configs.
    if (config["purpose"] != "pilot" or config["training"]["epochs"] != 1
            or config["training"]["batch_size"] != 4
            or config["pilot"] != {"train_batches": 2, "validation_batches": 2}):
        raise ValueError("Expected the two-batch, batch-size-four pilot fixture")
    config["device"] = "cpu"
    config["output_directory"] = str(output / "runs")
    config_path = output / "ce-cpu.yaml"
    config_path.write_text(yaml.safe_dump(config))
    teacher_run = run(config_path, "teacher", download=download)
    manifest_path = teacher_run / "teacher_manifest.json"
    teacher_manifest = json.loads(manifest_path.read_text())
    checkpoint = teacher_manifest["checkpoint_path"]
    original_teacher_sha = sha256_file(checkpoint)
    records = []
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for device in devices:
        for method in ("ce", "kd"):
            settings = copy.deepcopy(config)
            settings["device"] = device
            if method == "kd":
                settings.update(teacher_checkpoint=checkpoint, teacher_manifest=str(manifest_path),
                                allow_unvalidated_teacher=True)
                settings["loss"] = {"name": "kd", "ce_weight": 1.0, "kd_weight": 1.0,
                                    "temperature": 4.0, "warmup_epochs": 0}
            path = output / f"student-{method}-{device}.yaml"
            path.write_text(yaml.safe_dump(settings))
            run_output = run(path, "student")
            metadata = json.loads((run_output / "metadata.json").read_text())
            metrics = [json.loads(line) for line in (run_output / "metrics.jsonl").read_text().splitlines()]
            if metadata["test_set_used"] or metadata["is_research_result"]:
                raise RuntimeError("Pilot was incorrectly marked as formal/test-set evaluation")
            records.append({"role": "student", "method": method, "device": device,
                            "output_directory": str(run_output), "metrics": metrics,
                            "parameters": metadata["parameters"],
                            "conv_linear_flops": metadata["conv_linear_flops"]})
    if sha256_file(checkpoint) != original_teacher_sha:
        raise RuntimeError("Pilot teacher checkpoint changed")
    formal = copy.deepcopy(config)
    formal.update(purpose="baseline", status="agreed", teacher_checkpoint=checkpoint,
                  teacher_manifest=str(manifest_path), allow_unvalidated_teacher=False)
    try:
        read_teacher_spec(formal, dataset="cifar10", architecture="resnet20", num_classes=10)
    except ValueError as error:
        if "non-research" not in str(error):
            raise
    else:
        raise RuntimeError("Pilot teacher must be rejected for formal research")
    resume = check_cpu_resume(config, output)
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report = {"purpose": "real_image_integration_pilot_only", "dataset": "cifar10",
              "git_commit": git_commit,
              "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(),
              "python": platform.python_version(), "torch": str(torch.__version__),
              "training_code_sha256": training_code_digest("cifar10"),
              "controller_sha256": sha256_file(__file__),
              "test_set_used": False, "is_research_result": False,
              "teacher_run": str(teacher_run), "teacher_checkpoint_unchanged": True,
              "pilot_teacher_rejected_for_formal_use": True,
              "teacher_metrics": [json.loads(line) for line in (teacher_run / "metrics.jsonl").read_text().splitlines()],
              "student_checks": records, "cpu_resume": resume,
              "limitations": "2 batches per pilot, 20 images per CPU resume epoch; no convergence/accuracy conclusion or full-epoch timing estimate"}
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"REAL-IMAGE CHECKS PASSED. Report: {report_path}", flush=True)
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    check(download=parser.parse_args().download)
