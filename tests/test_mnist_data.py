"""Offline tests: synthetic labels/images only; no model training."""
import hashlib
import json

from PIL import Image
import pytest
import torch

from src.data import mnist
from src.utils import load_config


def test_stratified_split_is_complete_reproducible_and_preserves_rng():
    # Official MNIST training class counts, with synthetic labels only.
    counts = torch.tensor([5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949])
    targets = torch.repeat_interleave(torch.arange(10), counts)
    rng_before = torch.get_rng_state().clone()
    train, validation = mnist.stratified_split_indices(targets)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert len(train) == 54000
    assert len(validation) == 6000
    assert not set(train) & set(validation)
    assert sorted(train + validation) == list(range(60000))
    per_class = torch.bincount(targets[validation], minlength=10)
    assert torch.all((per_class - counts * 0.1).abs() < 1)
    assert mnist.stratified_split_indices(targets) == (train, validation)
    assert mnist.stratified_split_indices(targets, split_seed=43) != (train, validation)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, float("nan"), float("inf")])
def test_invalid_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="validation_fraction"):
        mnist.stratified_split_indices(torch.arange(10), fraction)


@pytest.mark.parametrize("targets", [[], [[0, 1]], [0.5, 1.5], [-1, 0], [0, 10]])
def test_invalid_targets_are_rejected(targets):
    with pytest.raises(ValueError):
        mnist.stratified_split_indices(targets)


def test_empty_partition_is_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        mnist.stratified_split_indices([0], validation_fraction=0.1)


def test_datasets_transform_manifest_and_no_test_label_access(monkeypatch, tmp_path):
    calls = []

    class FakeMNIST:
        def __init__(self, root, train, transform, download):
            calls.append((root, train, download))
            self.train = train
            self.transform = transform
            self._targets = torch.arange(10).repeat_interleave(20 if train else 2)

        @property
        def targets(self):
            assert self.train, "Test targets must not determine the split"
            return self._targets

        def __len__(self):
            return len(self._targets)

        def __getitem__(self, index):
            image = Image.new("L", (28, 28), color=255 if index % 2 else 0)
            return self.transform(image), int(self._targets[index])

    monkeypatch.setattr(mnist, "MNIST", FakeMNIST)
    path = tmp_path / "split.json"
    train, validation, testing = mnist.load_mnist_datasets(
        root="unused", split_manifest=path,
    )
    assert calls == [("unused", True, False), ("unused", False, False)]
    assert (len(train), len(validation), len(testing)) == (180, 20, 20)
    assert train.dataset is validation.dataset
    assert testing is not train.dataset
    for dataset in (train, validation, testing):
        image, label = dataset[0]
        assert image.shape == (1, 28, 28)
        assert image.dtype == torch.float32
        assert 0 <= float(image.min()) <= float(image.max()) <= 1
        assert 0 <= label <= 9
        assert torch.equal(image, dataset[0][0])

    original = path.read_bytes()
    manifest = json.loads(original)
    assert manifest["train_indices"] == train.indices
    assert manifest["validation_indices"] == validation.indices
    checksum = manifest.pop("sha256")
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(encoded).hexdigest() == checksum
    mnist.load_mnist_datasets(root="unused", split_manifest=path)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="refusing to overwrite"):
        mnist.load_mnist_datasets(root="unused", split_manifest=path, split_seed=43)
    assert path.read_bytes() == original


def test_mnist_config_records_pilot_data_settings():
    config = load_config("configs/mnist/pilot.yaml")
    dataset = config["dataset"]
    assert dataset["validation_fraction"] == 0.1
    assert dataset["split_seed"] == 42
    assert dataset["download"] is False
    assert dataset["preprocessing"] == "to_tensor"
    assert dataset["split_manifest"] == "data/mnist_split_s42.json"
    assert config["status"] == "provisional"
