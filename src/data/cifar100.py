"""Fixed validation split from the official TRAIN set; never opens the test set."""
import copy
# Re-export original helpers for existing callers/checkpoint identities.
from .splits import manifest_digest, split_manifest, save_manifest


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
