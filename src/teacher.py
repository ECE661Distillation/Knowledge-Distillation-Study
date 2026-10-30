"""Self-describing teacher checkpoints, with strict data-access and hash checks."""
import json
import math
from pathlib import Path
import torch
from src.models import resnet32x4
from src.utils import sha256_file


def read_teacher_spec(config, *, dataset="cifar100", architecture="resnet32x4", num_classes=100):
    """Validate files before dataset work; returned values are data, never commands."""
    checkpoint = Path(config.get("teacher_checkpoint") or "")
    manifest_path = Path(config.get("teacher_manifest") or "")
    if not checkpoint.is_file() or not manifest_path.is_file():
        raise ValueError("Set teacher_checkpoint and teacher_manifest to existing files")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or manifest.get("role") != "teacher":
        raise ValueError("Expected a version-1 teacher manifest")
    for key, expected in (("architecture", architecture), ("num_classes", num_classes),
                          ("dataset", dataset)):
        if manifest.get(key) != expected:
            raise ValueError(f"Teacher {key} mismatch")
    actual_sha = sha256_file(checkpoint)
    if manifest.get("checkpoint_sha256") != actual_sha:
        raise ValueError("Teacher checkpoint SHA-256 mismatch")
    teacher_config = manifest["config"]
    if teacher_config["loss"]["name"] != "ce" or teacher_config["model"]["teacher"] != architecture:
        raise ValueError("Teacher must originate from the supervised teacher architecture")
    if teacher_config["dataset"]["name"] != dataset:
        raise ValueError("Teacher source dataset mismatch")
    if dataset == "cifar10" and teacher_config["dataset"].get("preprocessing") != config["dataset"].get("preprocessing"):
        raise ValueError("Teacher preprocessing differs from the student protocol")
    if teacher_config["dataset"]["teacher_fraction"] != 1.0:
        raise ValueError("Teacher must use the full training portion")
    for key in ("validation_accuracy", "validation_cross_entropy"):
        value = manifest.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Teacher manifest needs finite {key}")
    if not 0 <= manifest["validation_accuracy"] <= 1 or manifest["validation_cross_entropy"] < 0:
        raise ValueError("Invalid teacher validation metrics")
    research_teacher = (manifest.get("purpose") == "baseline"
                        and manifest.get("training_complete") is True
                        and teacher_config.get("purpose") == "baseline"
                        and teacher_config.get("status") == "agreed"
                        and manifest.get("completed_epochs") == teacher_config["training"]["epochs"])
    if not research_teacher:
        if config["purpose"] == "baseline" or config.get("allow_unvalidated_teacher") is not True:
            raise ValueError("Development/pilot teacher allowed only in explicit non-research checks")
    return {"path": str(checkpoint), "sha256": actual_sha,
            "manifest_sha256": sha256_file(manifest_path), "manifest": manifest}


def load_teacher(spec, split, device, validation_examples, *, model_factory=None):
    manifest = spec["manifest"]
    if manifest.get("split_sha256") != split["sha256"]:
        raise ValueError("Teacher data split mismatch; refusing possible validation leakage")
    for key in ("validation_fraction", "split_seed"):
        if manifest["config"]["dataset"][key] != split[key]:
            raise ValueError(f"Teacher source {key} differs from shared split")
    if manifest.get("purpose") == "baseline" and manifest.get("training_complete") is True:
        if manifest.get("validation_examples") != validation_examples:
            raise ValueError("Teacher must have been evaluated on the complete shared validation split")
    if sha256_file(spec["path"]) != spec["sha256"]:
        raise ValueError("Teacher checkpoint changed after manifest validation")
    checkpoint = torch.load(spec["path"], map_location="cpu", weights_only=True)
    if checkpoint.get("config") != manifest["config"]:
        raise ValueError("Teacher checkpoint config differs from its manifest")
    for value in checkpoint["model"].values():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Teacher checkpoint contains non-finite state")
    # A teacher constructor must not change student initialization/augmentation RNG.
    with torch.random.fork_rng(devices=[]):
        teacher = (resnet32x4 if model_factory is None else model_factory)()
        teacher.load_state_dict(checkpoint["model"], strict=True)
    return teacher.to(device).eval().requires_grad_(False)
