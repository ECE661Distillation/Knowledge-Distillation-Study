"""MNIST datasets with a reproducible, stratified validation split.

No download or manifest write occurs on import. Call load_mnist_datasets with
an explicit manifest path; downloading additionally requires download=True.
"""
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor


def stratified_split_indices(targets, validation_fraction=0.1, split_seed=42):
    """Return disjoint indices into official training data, using a local RNG.

    Allocate round(N * validation_fraction) validation samples proportionally
    by class, assigning rounding remainders to the largest fractional quotas.
    """
    labels = torch.as_tensor(targets, device="cpu")
    if labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("targets must be a nonempty one-dimensional sequence")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError("targets must contain integer class indices")
    if ((labels < 0) | (labels > 9)).any():
        raise ValueError("MNIST targets must be between 0 and 9")
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    validation_size = round(len(labels) * validation_fraction)
    if not 0 < validation_size < len(labels):
        raise ValueError("split must leave both training and validation nonempty")

    classes, counts = torch.unique(labels, sorted=True, return_counts=True)
    quotas = counts.to(torch.float64) * (validation_size / len(labels))
    allocations = quotas.floor().to(torch.int64)
    remainder = validation_size - int(allocations.sum())
    priority = sorted(
        range(len(classes)), key=lambda i: (-float(quotas[i] - allocations[i]), i)
    )
    for i in priority[:remainder]:
        allocations[i] += 1

    generator = torch.Generator().manual_seed(split_seed)
    train_indices, validation_indices = [], []
    for label, validation_count in zip(classes, allocations.tolist()):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())

    # Interleave classes; training-time shuffle/initialization seeds are separate.
    def shuffle(indices):
        order = torch.randperm(len(indices), generator=generator).tolist()
        return [indices[i] for i in order]

    return shuffle(train_indices), shuffle(validation_indices)


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _save_split_manifest(path, targets, train_indices, validation_indices,
                         validation_fraction, split_seed):
    labels = torch.as_tensor(targets).tolist()
    manifest = {
        "version": 1,
        "dataset": "MNIST",
        "source": "official_training",
        "source_examples": len(labels),
        "targets_sha256": hashlib.sha256(_encoded(labels)).hexdigest(),
        "validation_fraction": validation_fraction,
        "split_seed": split_seed,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
    }
    manifest["sha256"] = hashlib.sha256(_encoded(manifest)).hexdigest()
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Existing split manifest differs; refusing to overwrite: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


def load_mnist_datasets(root="data", *, split_manifest,
                        validation_fraction=0.1, split_seed=42, download=False):
    """Return (train_subset, validation_subset, official_test_dataset).

    Images use ToTensor only: [1, 28, 28] floating pixels in [0, 1], with no
    random augmentation. Only official training targets determine the split.
    Persist exact indices and their checksum at split_manifest; an identical
    existing manifest is reused, while a different one is never overwritten.
    This function creates datasets, not loaders, and does not train a model.
    """
    transform = ToTensor()
    training = MNIST(root=root, train=True, transform=transform, download=download)
    testing = MNIST(root=root, train=False, transform=transform, download=download)
    train_indices, validation_indices = stratified_split_indices(
        training.targets, validation_fraction, split_seed
    )
    _save_split_manifest(
        split_manifest, training.targets, train_indices, validation_indices,
        validation_fraction, split_seed,
    )
    return Subset(training, train_indices), Subset(training, validation_indices), testing
