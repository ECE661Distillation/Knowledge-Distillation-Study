"""Bounded MNIST debug and preliminary pilot CPU workflows.

Reuses src.train.train_epoch, src.evaluate.evaluate and checkpoint helpers.
All methods use the same data subset and fresh seeded student initialization.
The held-out test dataset is never evaluated here.
"""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import math
import platform
from pathlib import Path
import shutil
import subprocess
import time

import torch
from torch.utils.data import DataLoader, Subset

from src.losses.objective import StudentObjective, validate_loss_config
from src.data.mnist import load_mnist_datasets
from src.evaluate import evaluate
from src.models.mlp import MNISTStudent, MNISTTeacher
from src.train import train_epoch
from src.utils import load_checkpoint, load_config, save_checkpoint, seed_everything


REPOSITORY = Path(__file__).resolve().parents[2]
SOURCES = [
    "src/data/mnist.py", "src/models/mlp.py", "src/train.py",
    "src/evaluate.py", "src/utils.py",
    "src/losses/kd.py", "src/losses/objective.py", "experiments/mnist/run.py",
]


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY / path


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _state_sha256(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _validate(config):
    def only(mapping, allowed, name):
        if not isinstance(mapping, dict):
            raise ValueError(f"{name} must be a mapping")
        unknown = set(mapping) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")

    only(config, ("purpose", "status", "formal_result", "result_classification", "seed", "device",
                  "cpu_threads", "dataset", "model", "training", "loss", "debug",
                  "output_directory", "checkpoint_directory"), "config")
    only(config["dataset"], ("root", "download", "preprocessing", "validation_fraction",
                             "split_seed", "split_manifest"), "dataset")
    only(config["model"], ("teacher_dropout",), "model")
    only(config["training"], ("batch_size", "epochs", "optimizer", "scheduler",
                              "max_seconds_per_method"), "training")
    only(config["training"]["optimizer"], ("name", "learning_rate", "weight_decay"), "optimizer")
    for value, name in ((config["seed"], "seed"), (config["dataset"]["split_seed"], "split_seed")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    purpose = config.get("purpose")
    if purpose not in ("debug", "pilot") or config.get("device") != "cpu":
        raise ValueError("Only debug or preliminary pilot CPU runs are supported")
    if config.get("formal_result", False) is not False:
        raise ValueError("MNIST pilot runs cannot be labeled as formal results")
    if purpose == "pilot" and config.get("status") != "provisional":
        raise ValueError("Pilot settings remain provisional; formal settings need team agreement")
    classification = "debug" if purpose == "debug" else "preliminary"
    if config.get("result_classification", classification) != classification:
        raise ValueError(f"result_classification must be {classification} for {purpose} runs")
    if config["dataset"]["download"] is not False:
        raise ValueError("Download is disabled in this runner")
    if config["dataset"]["preprocessing"] != "to_tensor":
        raise ValueError("Only the agreed ToTensor preprocessing is implemented")
    training = config["training"]
    if purpose == "debug":
        only(config["debug"], ("train_examples", "validation_examples"), "debug")
        for key in ("train_examples", "validation_examples"):
            if not isinstance(config["debug"][key], int) or not 1 <= config["debug"][key] <= 1024:
                raise ValueError("Debug subsets must contain 1 to 1024 examples")
    epoch_limit = 2 if purpose == "debug" else 10
    if not isinstance(training["epochs"], int) or not 1 <= training["epochs"] <= epoch_limit:
        raise ValueError("Debug checks are limited to two epochs; preliminary pilots to ten")
    if not isinstance(training["batch_size"], int) or training["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    if training["optimizer"]["name"] != "adam" or training["scheduler"] != "none":
        raise ValueError("Only Adam without a scheduler is implemented")
    time_limit = 120 if purpose == "debug" else 1800
    if not 0 < training["max_seconds_per_method"] <= time_limit:
        raise ValueError(f"Time limit must be in (0, {time_limit}] seconds")
    learning_rate = training["optimizer"]["learning_rate"]
    weight_decay = training["optimizer"]["weight_decay"]
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    validate_loss_config(config["loss"])
    loss = config["loss"]
    if loss["name"] != "kd" or loss["warmup_epochs"] != 0:
        raise ValueError("This pilot uses classical KD without warmup")
    if not math.isclose(loss["ce_weight"] + loss["kd_weight"], 1.0):
        raise ValueError("MNIST CE and KD weights must sum to one")
    if not isinstance(config["cpu_threads"], int) or not 1 <= config["cpu_threads"] <= 4:
        raise ValueError("CPU threads must be between 1 and 4")


class RecordedLoss:
    """Deadline/accuracy bookkeeping around the shared objective, without loss math."""
    def __init__(self, config, deadline):
        self.objective = StudentObjective(config)
        self.deadline = deadline
        self.examples = self.correct = 0

    def _check_deadline(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Per-method time limit reached")

    def _record_accuracy(self, logits, targets, loss):
        self.examples += len(targets)
        self.correct += int((logits.detach().argmax(1) == targets).sum())
        return loss

    def supervised(self, logits, targets):
        self._check_deadline()
        return self._record_accuracy(logits, targets, self.objective.supervised(logits, targets))

    def distill(self, student_logits, teacher_logits, targets):
        self._check_deadline()
        loss = self.objective.distill(student_logits, teacher_logits, targets)
        return self._record_accuracy(student_logits, targets, loss)


def _run_method(method, train, validation, config, group, checkpoint_root, teacher=None):
    seed_everything(config["seed"])
    model = MNISTTeacher(config["model"]["teacher_dropout"]) if method == "teacher" else MNISTStudent()
    initial_sha256 = _state_sha256(model)
    teacher_before = _state_sha256(teacher) if teacher is not None else None
    training = config["training"]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=training["optimizer"]["learning_rate"],
        weight_decay=training["optimizer"]["weight_decay"],
    )
    loader = DataLoader(
        train, batch_size=training["batch_size"], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(config["seed"]), drop_last=False,
    )
    validation_loader = DataLoader(
        validation, batch_size=training["batch_size"], shuffle=False,
        num_workers=0, drop_last=False,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    directory = group / method
    directory.mkdir()
    checkpoints = checkpoint_root / method
    checkpoints.mkdir(parents=True)
    resolved = copy.deepcopy(config)
    resolved.update({
        "method": method, "purpose": config["purpose"], "formal_result": False,
        "result_classification": "preliminary" if config["purpose"] == "pilot" else "debug",
        "student_initial_sha256": initial_sha256 if method != "teacher" else None,
        "split_sha256": json.loads(_path(config["dataset"]["split_manifest"]).read_text())["sha256"],
        "teacher_sha256": teacher_before,
        "code_snapshot": str(group / "source_snapshot"),
    })
    _write_json(directory / "resolved_config.json", resolved)
    started = time.monotonic()
    deadline = started + training["max_seconds_per_method"]
    history = []
    best_accuracy = -1.0
    best_epoch = None
    try:
        for epoch in range(1, training["epochs"] + 1):
            loss_config = config["loss"] if teacher is not None else {"name": "ce", "ce_weight": 1.0}
            objective = RecordedLoss(loss_config, deadline)
            objective.objective.begin_epoch(epoch)
            loss_fn = objective.distill if teacher is not None else objective.supervised
            loss = train_epoch(model, loader, optimizer, loss_fn, device="cpu", teacher=teacher)
            components = objective.objective.report()
            validation_metrics = evaluate(model, validation_loader, device="cpu")
            if objective.examples != len(train) or validation_metrics["examples"] != len(validation):
                raise RuntimeError("Training or validation sample count changed")
            row = {
                "epoch": epoch, "train_loss": loss,
                "train_ce": components["ce"],
                "train_kd_scaled": components.get("kd", 0.0),
                "train_accuracy": objective.correct / objective.examples,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_ce": validation_metrics["cross_entropy"],
                "train_examples": objective.examples,
                "validation_examples": validation_metrics["examples"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.monotonic() - started,
            }
            history.append(row)
            with (directory / "history.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            save_checkpoint(checkpoints / "last.pt", model, {**resolved, "epoch": epoch})
            if validation_metrics["accuracy"] > best_accuracy:
                best_accuracy = validation_metrics["accuracy"]
                best_epoch = epoch
                save_checkpoint(checkpoints / "best.pt", model, {**resolved, "epoch": epoch})
            print(f"{config['purpose'].upper()} {method} epoch {epoch}: loss={loss:.4f}, "
                  f"validation={validation_metrics['accuracy']:.4f}", flush=True)
    except TimeoutError:
        save_checkpoint(checkpoints / "interrupted.pt", model, resolved)
        raise

    # Avoid changing the training RNG while creating the verification model.
    with torch.random.fork_rng():
        restored = MNISTTeacher(config["model"]["teacher_dropout"]) if method == "teacher" else MNISTStudent()
    load_checkpoint(checkpoints / "best.pt", restored)
    reloaded = evaluate(restored, validation_loader, device="cpu")
    if reloaded["accuracy"] != best_accuracy or reloaded["examples"] != len(validation):
        raise RuntimeError("Reloaded checkpoint validation does not match")
    if teacher is not None:
        if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
            raise RuntimeError("Teacher was not frozen")
        if _state_sha256(teacher) != teacher_before:
            raise RuntimeError("Teacher weights changed during distillation")
    linear_macs = sum(layer.in_features * layer.out_features
                      for layer in model.modules() if isinstance(layer, torch.nn.Linear))
    result = {
        "method": method, "purpose": config["purpose"], "formal_result": False,
        "result_classification": "preliminary" if config["purpose"] == "pilot" else "debug",
        "parameters": sum(p.numel() for p in model.parameters()),
        "linear_macs_per_example": linear_macs,
        "linear_flops_per_example": 2 * linear_macs,
        "flops_convention": "2 FLOPs per linear MAC; excludes bias, ReLU, dropout and training",
        "initial_state_sha256": initial_sha256,
        "best_epoch": best_epoch, "best_validation_accuracy": best_accuracy,
        "checkpoint_reload_verified": True,
        "checkpoint_path": str(checkpoints / "best.pt"),
        "checkpoint_sha256": _file_sha256(checkpoints / "best.pt"),
        "teacher_checkpoint_sha256": resolved.get("teacher_checkpoint_sha256"),
        "teacher_frozen_verified": teacher is not None,
        "elapsed_seconds": time.monotonic() - started,
        "history_path": str(directory / "history.csv"),
        "checkpoint_scope": "model weights and config only; training resume is not implemented",
    }
    _write_json(directory / "result.json", result)
    return restored, result


def _load_teacher_run(directory, config, *, teacher_seed=None):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("formal_result") is not False:
        raise ValueError("Teacher run must be explicitly labeled non-formal")
    if summary["purpose"] != config["purpose"]:
        raise ValueError("Teacher run purpose differs; debug teachers cannot serve pilot runs")
    results = {result["method"]: result for result in summary["results"]}
    if not {"teacher", "student"} <= results.keys():
        raise ValueError("Teacher run must contain both supervised baselines")
    teacher_result = results["teacher"]
    path = Path(teacher_result["checkpoint_path"])
    if _file_sha256(path) != teacher_result["checkpoint_sha256"]:
        raise ValueError("Teacher checkpoint checksum mismatch")
    saved_config = json.loads((directory / "teacher/resolved_config.json").read_text())
    for key in ("dataset", "model", "training"):
        if saved_config[key] != config[key]:
            raise ValueError(f"Teacher baseline configuration differs: {key}")
    expected_seed = config["seed"] if teacher_seed is None else teacher_seed
    saved_seed = saved_config.get("seed")
    if type(saved_seed) is not int or saved_seed != expected_seed:
        raise ValueError(f"Teacher baseline seed is {saved_seed!r}, expected {expected_seed}")
    current_split = json.loads(_path(config["dataset"]["split_manifest"]).read_text())["sha256"]
    if saved_config["split_sha256"] != current_split:
        raise ValueError("Teacher baseline split fingerprint differs")
    teacher = MNISTTeacher(config["model"]["teacher_dropout"])
    checkpoint_config = load_checkpoint(path, teacher)
    checkpoint_seed = checkpoint_config.get("seed")
    if type(checkpoint_seed) is not int or checkpoint_seed != saved_seed:
        raise ValueError("Teacher checkpoint seed differs from the saved training configuration")
    teacher.eval()
    return teacher, teacher_result, results["student"]


def run(config_path="configs/mnist/debug.yaml", methods=None, teacher_run=None):
    config_path = _path(config_path)
    config = load_config(config_path)
    _validate(config)
    methods = list(methods or ["student", "teacher", "kd"])
    if methods not in (["student", "teacher", "kd"], ["student", "teacher"], ["kd"]):
        raise ValueError("Run all methods, the two baselines, or KD with a verified baseline run")
    if methods == ["kd"] and teacher_run is None:
        raise ValueError("KD requires the verified baseline run directory")
    if methods != ["kd"] and teacher_run is not None:
        raise ValueError("teacher_run is only used for a separate KD stage")
    teacher = teacher_result = student_result = kd_result = None
    if teacher_run is not None:
        teacher, teacher_result, student_result = _load_teacher_run(teacher_run, config)
    threads_before = torch.get_num_threads()
    torch.set_num_threads(config["cpu_threads"])
    try:
        train, validation, _test = load_mnist_datasets(
            root=_path(config["dataset"]["root"]),
            split_manifest=_path(config["dataset"]["split_manifest"]),
            validation_fraction=config["dataset"]["validation_fraction"],
            split_seed=config["dataset"]["split_seed"], download=False,
        )
        if config["purpose"] == "debug":
            sizes = config["debug"]
            if sizes["train_examples"] > len(train) or sizes["validation_examples"] > len(validation):
                raise ValueError("Debug subset exceeds available data")
        else:
            if (len(train), len(validation)) != (54000, 6000):
                raise ValueError("The preliminary pilot requires the full 54,000/6,000 split")
            sizes = {"train_examples": len(train), "validation_examples": len(validation)}
        subset = {
            "purpose": config["purpose"], "split_manifest": config["dataset"]["split_manifest"],
            "train_source_indices": train.indices[:sizes["train_examples"]],
            "validation_source_indices": validation.indices[:sizes["validation_examples"]],
        }
        train = Subset(train, range(sizes["train_examples"]))
        validation = Subset(validation, range(sizes["validation_examples"]))
        identifier = "mnist-" + config["purpose"] + "-s" + str(config["seed"]) + "-" + datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
        group = _path(config["output_directory"]) / identifier
        checkpoint_root = _path(config["checkpoint_directory"]) / identifier
        group.mkdir(parents=True, exist_ok=False)
        if checkpoint_root.exists():
            raise FileExistsError(checkpoint_root)
        snapshot = group / "source_snapshot"
        snapshot.mkdir()
        hashes = {}
        for relative in SOURCES:
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPOSITORY / relative, target)
            hashes[relative] = _file_sha256(target)
        shutil.copyfile(config_path, snapshot / "config.yaml")
        shutil.copyfile(_path(config["dataset"]["split_manifest"]), group / "split_manifest.json")
        _write_json(group / "data_indices.json", subset)
        _write_json(group / "provenance.json", {
            "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=REPOSITORY, text=True).strip() or "detached HEAD",
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True).strip(),
            "dirty_status": subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain=v1"], cwd=REPOSITORY, text=True),
            "source_sha256": hashes, "config_sha256": _file_sha256(config_path),
            "python": platform.python_version(), "torch": str(torch.__version__), "device": "cpu",
            "purpose": config["purpose"], "single_training_seed": True,
            "cpu_threads": config["cpu_threads"],
        })
        results = []
        if "student" in methods:
            _, student_result = _run_method("student", train, validation, config, group, checkpoint_root)
            results.append(student_result)
        if "teacher" in methods:
            teacher, teacher_result = _run_method("teacher", train, validation, config, group, checkpoint_root)
            results.append(teacher_result)
        matched = None
        if "kd" in methods:
            kd_config = copy.deepcopy(config)
            kd_config["teacher_checkpoint_sha256"] = teacher_result["checkpoint_sha256"]
            kd_config["teacher_run"] = str(teacher_run or group)
            _, kd_result = _run_method("kd", train, validation, kd_config, group, checkpoint_root, teacher)
            matched = student_result["initial_state_sha256"] == kd_result["initial_state_sha256"]
            if not matched:
                raise RuntimeError("Baseline and KD student initializations differ")
            results.append(kd_result)
        summary = {
            "purpose": config["purpose"], "formal_result": False,
            "result_classification": "preliminary" if config["purpose"] == "pilot" else "debug",
            "official_test_evaluated": False, "single_training_seed": True,
            "train_examples": len(train), "validation_examples": len(validation),
            "student_initializations_match": matched,
            "teacher_is_debug_checkpoint": config["purpose"] == "debug" if kd_result else None,
            "baseline_run": str(teacher_run) if teacher_run else None,
            "results": results,
        }
        _write_json(group / "summary.json", summary)
        print(f"{config['purpose'].upper()} run complete: {group}", flush=True)
        return group, summary
    finally:
        torch.set_num_threads(threads_before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mnist/debug.yaml")
    parser.add_argument("--methods", nargs="+", choices=["student", "teacher", "kd"])
    parser.add_argument("--teacher-run", help="Completed baseline run directory for the KD stage")
    args = parser.parse_args()
    run(args.config, args.methods, args.teacher_run)
