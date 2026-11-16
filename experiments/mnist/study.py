"""Matched MNIST temperature/missing-class studies using the shared pilot trainer.

Validation only; debug/preliminary labels and existing training limits remain.
No downloads, official-test evaluation, checkpoint overwrite or full resume.
"""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess

import torch
from torch.utils.data import DataLoader, Subset

from experiments.mnist import run as pilot
from src.data.mnist import load_mnist_datasets
from src.utils import load_config


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate(study):
    if set(study) != {"base_config", "temperatures", "missing_class"}:
        raise ValueError("Study requires exactly base_config, temperatures and missing_class")
    if not isinstance(study["base_config"], str) or not study["base_config"]:
        raise ValueError("base_config must be a nonempty repository-relative or absolute path")
    temperatures = study["temperatures"]
    if not isinstance(temperatures, list) or not temperatures or any(
        isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0
        for t in temperatures
    ):
        raise ValueError("temperatures must be a nonempty list of positive finite numbers")
    if len(set(temperatures)) != len(temperatures):
        raise ValueError("temperatures must be distinct")
    missing = study["missing_class"]
    if not isinstance(missing, dict) or set(missing) != {"selection_seed", "temperature"}:
        raise ValueError("missing_class requires selection_seed and temperature")
    seed = missing["selection_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("missing_class.selection_seed must be a nonnegative 63-bit integer")
    temperature = missing["temperature"]
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not (
        math.isfinite(temperature) and temperature > 0
    ):
        raise ValueError("missing_class.temperature must be positive and finite")


def restrict_training(train, selection_seed):
    """Filter only the fixed training portion; keep original order and global RNG."""
    digit = int(torch.randint(10, (), generator=torch.Generator().manual_seed(selection_seed)))
    labels = torch.as_tensor(train.dataset.targets)[train.indices]
    kept = [index for index, label in zip(train.indices, labels.tolist()) if label != digit]
    if len(kept) in (0, len(train)):
        raise ValueError("Training subset must contain both omitted and retained classes")
    return Subset(train.dataset, kept), digit


@torch.no_grad()
def evaluate_classes(model, validation, batch_size):
    """Ten-class validation confusion matrix: true rows, predicted columns."""
    model.eval()
    confusion = torch.zeros(10, 10, dtype=torch.int64)
    loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(0))
    for inputs, targets in loader:
        logits = model(inputs)
        if logits.shape != (len(targets), 10) or not torch.isfinite(logits).all():
            raise ValueError("Evaluation requires finite logits with ten outputs")
        if targets.dtype != torch.int64 or ((targets < 0) | (targets > 9)).any():
            raise ValueError("Evaluation targets must be integer digits 0 through 9")
        pairs = targets.cpu() * 10 + logits.argmax(1).cpu()
        confusion += torch.bincount(pairs, minlength=100).reshape(10, 10)
    counts = confusion.sum(1)
    total = int(counts.sum())
    if not total:
        raise ValueError("Empty validation set")
    return {
        "examples": total, "accuracy": int(confusion.diag().sum()) / total,
        "confusion_matrix": confusion.tolist(), "confusion_orientation": "true_rows_predicted_columns",
        "per_class": [{"class": i, "examples": int(counts[i]), "correct": int(confusion[i, i]),
                       "accuracy": int(confusion[i, i]) / int(counts[i]) if counts[i] else None}
                      for i in range(10)],
    }


def _write_csv(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config_path="configs/mnist/study_debug.yaml", *, teacher_run=None, teacher_seed=None, stages=None):
    config_path = pilot._path(config_path)
    study = load_config(config_path)
    _validate(study)
    base_path = pilot._path(study["base_config"])
    config = load_config(base_path)
    pilot._validate(config)
    if teacher_seed is not None and (
        teacher_run is None or type(teacher_seed) is not int or teacher_seed < 0
    ):
        raise ValueError("teacher_seed must be a nonnegative integer and requires teacher_run")
    student_seed = config["seed"]
    teacher_seed = student_seed if teacher_seed is None else teacher_seed
    stages = list(["temperature", "missing_class"] if stages is None else stages)
    if not stages or len(set(stages)) != len(stages) or set(stages) - {"temperature", "missing_class"}:
        raise ValueError("stages must contain temperature and/or missing_class without duplicates")
    threads_before = torch.get_num_threads()
    torch.set_num_threads(config["cpu_threads"])
    try:
        train, validation, _unused_test = load_mnist_datasets(
            root=pilot._path(config["dataset"]["root"]), download=False,
            split_manifest=pilot._path(config["dataset"]["split_manifest"]),
            validation_fraction=config["dataset"]["validation_fraction"],
            split_seed=config["dataset"]["split_seed"],
        )
        if config["purpose"] == "debug":
            sizes = config["debug"]
            if sizes["train_examples"] > len(train) or sizes["validation_examples"] > len(validation):
                raise ValueError("Debug subset exceeds available data")
            train = Subset(train.dataset, train.indices[:sizes["train_examples"]])
            validation = Subset(validation.dataset, validation.indices[:sizes["validation_examples"]])
        elif (len(train), len(validation)) != (54000, 6000):
            raise ValueError("Preliminary studies require the full 54,000/6,000 split")
        restricted, digit = restrict_training(train, study["missing_class"]["selection_seed"])
        val_labels = torch.as_tensor(validation.dataset.targets)[validation.indices]
        if set(val_labels.tolist()) != set(range(10)):
            raise ValueError("Study validation must include all ten classes")
        teacher = teacher_result = None
        if teacher_run is not None:
            teacher_run = pilot._path(teacher_run)
            teacher, teacher_result, _historical_student = pilot._load_teacher_run(
                teacher_run, config, teacher_seed=teacher_seed,
            )
            old_indices = json.loads((teacher_run / "data_indices.json").read_text())
            if old_indices["train_source_indices"] != list(train.indices) or old_indices[
                "validation_source_indices"
            ] != list(validation.indices):
                raise ValueError("Teacher data access differs from the study's fixed split/subset")

        identifier = "mnist-study-" + config["purpose"] + "-s" + str(config["seed"]) + "-" + datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
        group = pilot._path(config["output_directory"]) / identifier
        checkpoints = pilot._path(config["checkpoint_directory"]) / identifier
        if checkpoints.exists():
            raise FileExistsError(checkpoints)
        group.mkdir(parents=True, exist_ok=False)
        snapshot = group / "source_snapshot"
        snapshot.mkdir()
        sources = pilot.SOURCES + ["experiments/mnist/study.py", "experiments/mnist/report.py"]
        hashes = {}
        for source in sources:
            target = snapshot / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pilot.REPOSITORY / source, target)
            hashes[source] = pilot._file_sha256(target)
        shutil.copyfile(config_path, group / "study_config.yaml")
        shutil.copyfile(base_path, group / "base_config.yaml")
        shutil.copyfile(pilot._path(config["dataset"]["split_manifest"]), group / "split_manifest.json")
        access = {
            "teacher_train_source_indices": list(train.indices),
            "full_student_train_source_indices": list(train.indices),
            "restricted_student_train_source_indices": list(restricted.indices),
            "validation_source_indices": list(validation.indices),
            "omitted_class": digit, "selection_seed": study["missing_class"]["selection_seed"],
            "selection_algorithm": "torch.randint(10) with a local CPU generator; before model selection",
            "ce_access": "same restricted examples as KD; no omitted-class labeled examples",
            "kd_access": "teacher predictions only on examples available to the student",
        }
        access["full_train_sha256"] = _digest(list(train.indices))
        access["restricted_train_sha256"] = _digest(list(restricted.indices))
        pilot._write_json(group / "data_access.json", access)
        pilot._write_json(group / "provenance.json", {
            "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=pilot.REPOSITORY, text=True).strip(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pilot.REPOSITORY, text=True).strip(),
            "dirty_status": subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain=v1"], cwd=pilot.REPOSITORY, text=True),
            "source_sha256": hashes, "study_config_sha256": pilot._file_sha256(config_path),
            "base_config_sha256": pilot._file_sha256(base_path), "python": platform.python_version(),
            "torch": str(torch.__version__), "device": "cpu", "cpu_threads": config["cpu_threads"],
            "stages": stages, "formal_result": False,
            "teacher_seed": teacher_seed, "student_seed": student_seed,
        })
        if teacher is None:
            teacher, teacher_result = pilot._run_method("teacher", train, validation, config, group, checkpoints)
        teacher.requires_grad_(False).eval()
        teacher_before = pilot._state_sha256(teacher)
        teacher_metrics = evaluate_classes(teacher, validation, config["training"]["batch_size"])
        if teacher_metrics["accuracy"] != teacher_result["best_validation_accuracy"]:
            raise ValueError("Re-evaluated teacher accuracy differs from its recorded validation result")
        pilot._write_json(group / "teacher_validation.json", teacher_metrics)
        plan = []
        if "temperature" in stages:
            plan.append(("full_ce", train, None))
            plan.extend((f"kd_t{float(t):.17g}", train, float(t)) for t in study["temperatures"])
        if "missing_class" in stages:
            plan.extend([("missing_ce", restricted, None),
                         ("missing_kd", restricted, float(study["missing_class"]["temperature"]))])
        results, table, class_rows = [], [], []
        for name, training_set, temperature in plan:
            current = copy.deepcopy(config)
            if temperature is not None:
                current["loss"]["temperature"] = temperature
            else:
                current["loss"] = {"name": "ce", "ce_weight": 1.0}
            current.update(study_condition=name, omitted_class=digit,
                           student_data_sha256=_digest(list(training_set.indices)),
                           teacher_data_sha256=access["full_train_sha256"])
            if temperature is not None:
                current.update(teacher_seed=teacher_seed,
                               teacher_checkpoint_sha256=teacher_result["checkpoint_sha256"],
                               teacher_run=str(teacher_run or group))
            model, result = pilot._run_method(name, training_set, validation, current, group, checkpoints,
                                              teacher if temperature is not None else None)
            metrics = evaluate_classes(model, validation, config["training"]["batch_size"])
            if metrics["accuracy"] != result["best_validation_accuracy"]:
                raise RuntimeError("Per-class validation differs from best-checkpoint validation")
            pilot._write_json(group / name / "validation_classes.json", metrics)
            _write_csv(group / name / "confusion_matrix.csv", [
                {"true_class": i, **{f"predicted_{j}": value for j, value in enumerate(row)}}
                for i, row in enumerate(metrics["confusion_matrix"])])
            result.update(temperature=temperature, training_examples=len(training_set),
                          effective_loss=copy.deepcopy(current["loss"]),
                          optimizer_steps_per_epoch=math.ceil(len(training_set) / config["training"]["batch_size"]),
                          optimizer_steps_completed=math.ceil(len(training_set) / config["training"]["batch_size"]) * config["training"]["epochs"],
                          student_data_sha256=current["student_data_sha256"],
                          omitted_class_accuracy=metrics["per_class"][digit]["accuracy"])
            results.append(result)
            table.append({"condition": name, "temperature": temperature, "omitted_class": digit,
                          "train_examples": len(training_set), "validation_accuracy": metrics["accuracy"],
                          "optimizer_steps_completed": result["optimizer_steps_completed"],
                          "omitted_class_accuracy": result["omitted_class_accuracy"],
                          "best_epoch": result["best_epoch"], "parameters": result["parameters"],
                          "linear_flops_per_example": result["linear_flops_per_example"],
                          "formal_result": False})
            class_rows.extend({"condition": name, **row} for row in metrics["per_class"])
        if len({r["initial_state_sha256"] for r in results}) != 1:
            raise RuntimeError("Student initializations do not match")
        if pilot._state_sha256(teacher) != teacher_before or pilot._file_sha256(
            teacher_result["checkpoint_path"]
        ) != teacher_result["checkpoint_sha256"]:
            raise RuntimeError("Teacher weights/checkpoint changed")
        baselines = {r["condition"]: r["validation_accuracy"] for r in table}
        for row in table:
            baseline = baselines["missing_ce" if row["condition"].startswith("missing_") else "full_ce"]
            row["gain_over_matched_ce_pp"] = 100 * (row["validation_accuracy"] - baseline)
        _write_csv(group / "accuracy.csv", table)
        _write_csv(group / "per_class.csv", class_rows)
        summary = {
            "purpose": config["purpose"], "formal_result": False,
            "result_classification": "preliminary" if config["purpose"] == "pilot" else "debug",
            "official_test_evaluated": False, "single_training_seed": teacher_seed == student_seed,
            "seed": student_seed, "teacher_seed": teacher_seed, "student_seed": student_seed,
            "stages": stages, "omitted_class": digit, "validation_examples": len(validation),
            "teacher_run": str(teacher_run or group), "teacher": teacher_result,
            "teacher_checkpoint_sha256": teacher_result["checkpoint_sha256"],
            "teacher_frozen_verified": True, "student_initializations_match": True,
            "missing_class_ce_and_kd_share_subset": "missing_class" in stages,
            "checkpoint_selection": "best overall validation accuracy; earliest tie; no test access",
            "missing_class_temperature": study["missing_class"]["temperature"], "results": results,
        }
        pilot._write_json(group / "summary.json", summary)
        print(f"Study complete ({summary['result_classification']}): {group}", flush=True)
        return group, summary
    finally:
        torch.set_num_threads(threads_before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mnist/study_debug.yaml")
    parser.add_argument("--teacher-run", help="Verified baseline run; otherwise train one new teacher")
    parser.add_argument("--teacher-seed", type=int,
                        help="Expected training seed of --teacher-run, defaults to the configured student seed")
    parser.add_argument("--stages", nargs="+", choices=["temperature", "missing_class"])
    args = parser.parse_args()
    run(args.config, teacher_run=args.teacher_run, teacher_seed=args.teacher_seed, stages=args.stages)
