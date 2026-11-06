"""Recheck a relocated teacher on the shared validation split, without training.

Expected hashes come from the sender through the agreed handoff. This command
does not download data, use the test set, alter manifests or approve a protocol.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.cifar100 import cifar100_training_sets, manifest_digest
from src.evaluate import evaluate
from src.teacher import load_teacher, read_teacher_spec
from src.utils import choose_device, load_config, sha256_file


def verify(config, checkpoint, manifest_path, split_path, *, checkpoint_sha256,
           manifest_sha256, minimum_accuracy, allow_development=False):
    """Return evidence; callers still review complete curves and provenance."""
    if (isinstance(minimum_accuracy, bool)
            or not isinstance(minimum_accuracy, (int, float))
            or not math.isfinite(minimum_accuracy)
            or not 0 <= minimum_accuracy <= 1):
        raise ValueError("minimum_accuracy must be an explicit fraction in [0, 1]")
    for path, expected, label in ((checkpoint, checkpoint_sha256, "checkpoint"),
                                  (manifest_path, manifest_sha256, "manifest")):
        if (not isinstance(expected, str) or len(expected) != 64
                or any(c not in "0123456789abcdef" for c in expected)):
            raise ValueError(f"Set the sender's SHA-256 for {label}")
        if sha256_file(path) != expected:
            raise ValueError(f"Sender {label} SHA-256 mismatch")
    consumer = copy.deepcopy(config)
    if consumer.get("purpose") != "baseline" or consumer["dataset"]["name"] != "cifar100":
        raise ValueError("Use a CIFAR-100 baseline consumer configuration")
    consumer.update(teacher_checkpoint=str(checkpoint), teacher_manifest=str(manifest_path),
                    allow_unvalidated_teacher=allow_development)
    if allow_development:
        consumer["purpose"] = "development"
    spec = read_teacher_spec(consumer)
    manifest = spec["manifest"]
    if manifest["validation_accuracy"] < minimum_accuracy:
        raise ValueError("Teacher is below the explicitly supplied accuracy threshold")
    source_split = json.loads(Path(split_path).read_text())
    split_body = {k: v for k, v in source_split.items() if k != "sha256"}
    if source_split.get("sha256") != manifest_digest(split_body):
        raise ValueError("Saved split manifest checksum mismatch")
    dataset = consumer["dataset"]
    _, validation, split = cifar100_training_sets(
        dataset["root"], dataset["validation_fraction"], dataset["split_seed"], False)
    if source_split != split:
        raise ValueError("Saved split differs from the local official-training split")
    threads = consumer.get("cpu_threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("Set positive cpu_threads")
    device = choose_device(consumer["device"])
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        teacher = load_teacher(spec, split, device, len(validation))
        loader = DataLoader(validation, batch_size=consumer["training"]["batch_size"],
                            shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(consumer["seed"]))
        metrics = evaluate(teacher, loader, device)
    finally:
        torch.set_num_threads(previous_threads)
    if metrics["examples"] != manifest["validation_examples"]:
        raise ValueError("Teacher validation example count mismatch")
    # Accuracy allows one validation example across numerical backends. CE uses
    # an explicit fixed tolerance; never silently relax it after a failed check.
    accuracy_tolerance = 1 / len(validation)
    if abs(metrics["accuracy"] - manifest["validation_accuracy"]) > accuracy_tolerance + 1e-12:
        raise ValueError("Reloaded teacher accuracy differs from its manifest")
    if not math.isclose(metrics["cross_entropy"], manifest["validation_cross_entropy"],
                        rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError("Reloaded teacher cross entropy differs from its manifest")
    if metrics["accuracy"] < minimum_accuracy:
        raise ValueError("Reloaded teacher is below the supplied accuracy threshold")
    # Recheck the original artifacts after evaluation as well as before loading.
    if sha256_file(checkpoint) != checkpoint_sha256 or sha256_file(manifest_path) != manifest_sha256:
        raise ValueError("Teacher artifacts changed during verification")
    formal = (not allow_development and manifest["purpose"] == "baseline"
              and manifest["training_complete"] is True)
    return {
        "purpose": "teacher_handoff_verification", "is_research_result": False,
        "research_teacher_checks_passed": formal, "protocol_approval_granted": False,
        "development_override_used": allow_development,
        "checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": checkpoint_sha256,
        "manifest": str(Path(manifest_path).resolve()), "manifest_sha256": manifest_sha256,
        "split_sha256": split["sha256"], "source": manifest.get("source"),
        "architecture": manifest["architecture"], "teacher_seed": manifest["config"]["seed"],
        "completed_epochs": manifest["completed_epochs"], "best_epoch": manifest["best_epoch"],
        "validation": metrics, "minimum_accuracy": minimum_accuracy,
        "accuracy_tolerance": accuracy_tolerance, "ce_rtol": 1e-4, "ce_atol": 1e-5,
        "device": str(device), "torch": str(torch.__version__), "test_set_used": False,
        "frozen": not teacher.training and all(not p.requires_grad for p in teacher.parameters()),
        "remaining_review": "Review all training curves, source metadata, environment and team approval",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Consumer KD/DKD baseline config")
    parser.add_argument("--checkpoint", required=True, help="Actual local best checkpoint path")
    parser.add_argument("--manifest", required=True, help="Original unmodified teacher manifest")
    parser.add_argument("--split", required=True, help="Original split.json")
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--minimum-accuracy", required=True, type=float,
                        help="Team-selected acceptance threshold, as a fraction; no default")
    parser.add_argument("--allow-development", action="store_true",
                        help="Wiring check only; can never certify a research teacher")
    parser.add_argument("--output", required=True, help="New local verification JSON under outputs/")
    args = parser.parse_args()
    try:
        output = Path(args.output)
        if output.exists():
            raise ValueError("Choose a new output path; existing evidence is never overwritten")
        report = verify(load_config(args.config), args.checkpoint, args.manifest, args.split,
                        checkpoint_sha256=args.checkpoint_sha256, manifest_sha256=args.manifest_sha256,
                        minimum_accuracy=args.minimum_accuracy, allow_development=args.allow_development)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            json.dump(report, stream, indent=2)
        print(json.dumps(report, indent=2))
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
