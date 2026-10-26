"""Fixed validation split from the official TRAIN set; never opens the test set."""
import copy
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def manifest_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def split_manifest(targets, validation_fraction, split_seed):
    """Stratify by class. Indices refer only to the official training set order."""
    if not isinstance(validation_fraction, (int, float)) or not (
        math.isfinite(validation_fraction) and 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be explicitly set between 0 and 1")
    if not isinstance(split_seed, int) or isinstance(split_seed, bool):
        raise ValueError("split_seed must be an integer")
    targets = [int(target) for target in targets]
    by_class = defaultdict(list)
    for index, target in enumerate(targets):
        by_class[target].append(index)
    if not by_class:
        raise ValueError("Cannot split an empty dataset")
    rng = random.Random(split_seed)
    training, validation = [], []
    for target in sorted(by_class):
        indices = by_class[target].copy()
        rng.shuffle(indices)
        size = round(len(indices) * validation_fraction)
        if not 0 < size < len(indices):
            raise ValueError("Each class needs at least one training and validation sample")
        validation.extend(indices[:size])
        training.extend(indices[size:])
    manifest = {
        "version": 1,
        "dataset": "cifar100",
        "source": "official_training_set",
        "target_order_sha256": manifest_digest(targets),
        "validation_fraction": validation_fraction,
        "split_seed": split_seed,
        "train_indices": sorted(training),
        "validation_indices": sorted(validation),
    }
    manifest["sha256"] = manifest_digest(manifest)
    return manifest


def save_manifest(path, manifest):
    """Never replace an existing split with different content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Existing split differs: {path}")
        return
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2)


def cifar100_training_sets(root, validation_fraction, split_seed, download=False):
    # Lazy import keeps split utilities usable without torchvision image operations.
    from torch.utils.data import Subset
    from torchvision import datasets, transforms

    normalize = transforms.Normalize(
        (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    )
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    validation_transform = transforms.Compose([transforms.ToTensor(), normalize])
    training = datasets.CIFAR100(root=root, train=True, download=download,
                                transform=train_transform)
    validation = copy.copy(training)
    validation.transform = validation_transform
    manifest = split_manifest(training.targets, validation_fraction, split_seed)
    return (Subset(training, manifest["train_indices"]),
            Subset(validation, manifest["validation_indices"]), manifest)
