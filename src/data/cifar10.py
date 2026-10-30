"""CIFAR-10 train/validation data; test set is never opened here."""
import copy
import math
from torch.utils.data import Subset
from torchvision import datasets, transforms
from .splits import split_manifest


def validate_preprocessing(preprocessing):
    if not isinstance(preprocessing, dict):
        raise ValueError("preprocessing must be a mapping")
    if set(preprocessing) != {"mean", "std", "augment"}:
        raise ValueError("preprocessing requires exactly mean, std, augment")
    for key in ("mean", "std"):
        values = preprocessing[key]
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError(f"preprocessing.{key} needs three values")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid preprocessing.{key}")
            if key == "std" and value <= 0:
                raise ValueError("preprocessing.std must be positive")
    if not isinstance(preprocessing["augment"], bool):
        raise ValueError("preprocessing.augment must be boolean")


def cifar10_training_sets(root, validation_fraction, split_seed, download=False, *, preprocessing):
    validate_preprocessing(preprocessing)
    normalize = transforms.Normalize(preprocessing["mean"], preprocessing["std"])
    augmentation = ([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
                    if preprocessing["augment"] else [])
    train_transform = transforms.Compose(augmentation + [transforms.ToTensor(), normalize])
    val_transform = transforms.Compose([transforms.ToTensor(), normalize])
    training = datasets.CIFAR10(root=root, train=True, transform=train_transform, download=download)
    validation = copy.copy(training)
    validation.transform = val_transform
    manifest = split_manifest(training.targets, validation_fraction, split_seed, dataset="cifar10")
    return (Subset(training, manifest["train_indices"]),
            Subset(validation, manifest["validation_indices"]), manifest)
