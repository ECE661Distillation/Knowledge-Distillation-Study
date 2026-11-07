"""CIFAR-10 dataset and real ResNet run integration using fake images, no downloads."""
import copy
import json

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from src.data.cifar10 import cifar10_training_sets, validate_preprocessing
from src.data.splits import split_manifest, save_manifest
from src.teacher import read_teacher_spec
from src.utils import load_config, sha256_file
from scripts import run_cifar10 as runner


class FakeCifar10:
    calls = []

    def __init__(self, root, train, transform, download):
        assert train is True, "Test set must never be opened"
        self.calls.append({"train": train, "download": download})
        self.targets = list(range(10)) * 4
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        data = (np.arange(3072).reshape(32, 32, 3) + index).astype(np.uint8)
        return self.transform(Image.fromarray(data)), self.targets[index]


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def fake_data(monkeypatch):
    import src.data.cifar10 as module
    FakeCifar10.calls.clear()
    monkeypatch.setattr(module.datasets, "CIFAR10", FakeCifar10)


@pytest.fixture
def config(tmp_path):
    cfg = load_config("configs/cifar10/ce_pilot.yaml")
    cfg["dataset"].update(root=str(tmp_path / "data"), validation_fraction=0.25)
    cfg["output_directory"] = str(tmp_path / "outputs")
    return cfg


def write_config(tmp_path, config, name="run.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    return path


def rows(output):
    return [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]


def test_dataset_split_transforms_and_explicit_download(fake_data):
    preprocessing = {"mean": [0.5] * 3, "std": [0.5] * 3, "augment": True}
    training, validation, manifest = cifar10_training_sets("unused", 0.25, 42, preprocessing=preprocessing)
    assert manifest["dataset"] == "cifar10"
    assert len(training) == 30 and len(validation) == 10
    assert set(training.indices).isdisjoint(validation.indices)
    assert set(training.indices) | set(validation.indices) == set(range(40))
    assert [manifest["validation_indices"].count(i) for i in manifest["validation_indices"]] == [1] * 10
    assert sorted(validation.dataset.targets[i] for i in validation.indices) == list(range(10))
    assert training[0][0].shape == (3, 32, 32)
    torch.testing.assert_close(validation[0][0], validation[0][0], rtol=0, atol=0)
    assert len(training.dataset.transform.transforms) == 4
    assert len(validation.dataset.transform.transforms) == 2
    crop, flip, _, normalize = training.dataset.transform.transforms
    assert crop.size == (32, 32) and crop.padding == 4 and flip.p == 0.5
    assert list(normalize.mean) == preprocessing["mean"]
    assert list(normalize.std) == preprocessing["std"]
    assert FakeCifar10.calls == [{"train": True, "download": False}]
    cifar10_training_sets("unused", 0.25, 42, download=True, preprocessing=preprocessing)
    assert FakeCifar10.calls[-1]["download"] is True


def test_split_identity_and_no_rng_side_effect(tmp_path):
    state = torch.get_rng_state().clone()
    first = split_manifest(list(range(10)) * 10, 0.1, 42, dataset="cifar10")
    assert torch.equal(state, torch.get_rng_state())
    assert first == split_manifest(list(range(10)) * 10, 0.1, 42, dataset="cifar10")
    assert first["sha256"] != split_manifest(list(range(10)) * 10, 0.1, 43, dataset="cifar10")["sha256"]
    # Dataset labels are included in hashes, even when underlying targets match.
    assert first["sha256"] != split_manifest(list(range(10)) * 10, 0.1, 42)["sha256"]
    path = tmp_path / "split.json"
    save_manifest(path, first)
    save_manifest(path, first)
    with pytest.raises(ValueError, match="differs"):
        save_manifest(path, {**first, "split_seed": 9})


@pytest.mark.parametrize("change", [
    {"std": [0, 1, 1]}, {"std": [float("nan"), 1, 1]},
    {"mean": [0, 0]}, {"augment": "yes"}, {"unknown": 3},
])
def test_invalid_preprocessing_rejected(change):
    values = {"mean": [0.5] * 3, "std": [0.5] * 3, "augment": True}
    values.update(change)
    with pytest.raises(ValueError):
        validate_preprocessing(values)


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(purpose="baseline"),
    lambda c: c["model"].update(student="resnet8x4"),
    lambda c: c["dataset"].update(student_fraction=0.5),
    lambda c: c["loss"].update(name="dkd"),
    lambda c: c["training"].update(epochs=2),
])
def test_invalid_or_unagreed_config_cannot_access_data(fake_data, config, tmp_path, mutate):
    mutate(config)
    with pytest.raises(ValueError):
        runner.run(write_config(tmp_path, config), "student")
    assert not FakeCifar10.calls


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_real_teacher_and_student_ce_then_kd(fake_data, config, tmp_path, monkeypatch, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable; CPU path remains required")
    config["device"] = device
    import src.models.cifar_resnet as models
    factory = models.resnet56
    initial_students = []
    from scripts import run_cifar100 as shared_runner
    original_train_epoch = shared_runner.train_epoch
    training_inputs = []

    def record_training_inputs(model, loader, *args, **kwargs):
        recorded = []
        training_inputs.append(recorded)

        def batches():
            for x, y in loader:
                recorded.append((x.clone(), y.clone()))
                yield x, y

        return original_train_epoch(model, batches(), *args, **kwargs)

    monkeypatch.setattr(shared_runner, "train_epoch", record_training_inputs)

    def student_factory():
        model = factory()
        initial_students.append({key: value.clone() for key, value in model.state_dict().items()})
        return model

    monkeypatch.setattr(models, "resnet56", student_factory)
    teacher_output = runner.run(write_config(tmp_path, config, "teacher.yaml"), "teacher")
    student_output = runner.run(write_config(tmp_path, config, "student.yaml"), "student")
    teacher_manifest_path = teacher_output / "teacher_manifest.json"
    manifest = json.loads(teacher_manifest_path.read_text())
    assert manifest["dataset"] == "cifar10" and manifest["architecture"] == "resnet20"
    assert manifest["num_classes"] == 10 and manifest["purpose"] == "pilot"
    kd = copy.deepcopy(config)
    kd.update(teacher_manifest=str(teacher_manifest_path), teacher_checkpoint=manifest["checkpoint_path"],
              allow_unvalidated_teacher=True)
    kd["loss"] = {"name": "kd", "temperature": 4.0, "ce_weight": 1.0,
                  "kd_weight": 1.0, "warmup_epochs": 0}
    before = sha256_file(kd["teacher_checkpoint"])
    kd_output = runner.run(write_config(tmp_path, kd, "kd.yaml"), "student")
    assert sha256_file(kd["teacher_checkpoint"]) == before
    record = rows(kd_output)[0]
    assert set(record["loss_components"]) == {"ce", "kd", "total"}
    assert record["training_examples"] == 8 and record["validation_examples"] == 8
    for output in (teacher_output, student_output, kd_output):
        metadata = json.loads((output / "metadata.json").read_text())
        assert not metadata["test_set_used"] and not metadata["is_research_result"]
        assert metadata["training_code_sha256"]
        assert (output / "last.pt").is_file()
    # Check both initialization and actual shuffled/augmented batches, not just config seeds.
    assert len(initial_students) == 2
    for key in initial_students[0]:
        torch.testing.assert_close(initial_students[0][key], initial_students[1][key], rtol=0, atol=0)
    assert len(training_inputs) == 3  # teacher CE, student CE, student KD
    assert len(training_inputs[1]) == len(training_inputs[2]) == 2
    for ce_batch, kd_batch in zip(training_inputs[1], training_inputs[2]):
        for ce_value, kd_value in zip(ce_batch, kd_batch):
            torch.testing.assert_close(ce_value, kd_value, rtol=0, atol=0)
    ce_first = rows(student_output)[0]
    assert record["loss_components"]["ce"] != 0
    assert ce_first["training_examples"] == record["training_examples"]
    # Pilot source can never be used as a formal teacher.
    research = copy.deepcopy(kd)
    research.update(purpose="baseline", status="agreed", allow_unvalidated_teacher=False)
    with pytest.raises(ValueError, match="non-research"):
        read_teacher_spec(research, dataset="cifar10", architecture="resnet20", num_classes=10)
    wrong = copy.deepcopy(kd)
    wrong["dataset"]["preprocessing"]["std"] = [1.0] * 3
    with pytest.raises(ValueError, match="preprocessing"):
        runner.run(write_config(tmp_path, wrong, "wrong.yaml"), "student")


def test_resume_replays_next_epoch_with_augmented_images(fake_data, config, tmp_path):
    config.update(purpose="development")
    config["training"]["epochs"] = 2
    config["training"]["scheduler"] = {"name": "multistep", "milestones": [1], "gamma": 0.1}
    path = write_config(tmp_path, config)
    complete = runner.run(path, "student")
    first = runner.run(path, "student", stop_after_epoch=1)
    restored = runner.run(path, "student", resume=first / "last.pt")
    expected = torch.load(complete / "last.pt", weights_only=True)
    actual = torch.load(restored / "last.pt", weights_only=True)
    for name, tensor in expected["model"].items():
        torch.testing.assert_close(actual["model"][name], tensor, rtol=0, atol=0)
    assert actual["scheduler"] == expected["scheduler"]
    assert rows(restored)[0]["epoch"] == 2
    assert rows(restored)[0]["loss"] == rows(complete)[1]["loss"]


def test_missing_teacher_fails_before_data(fake_data, config, tmp_path):
    config["loss"] = {"name": "kd", "temperature": 4.0, "ce_weight": 1.0,
                      "kd_weight": 1.0, "warmup_epochs": 0}
    with pytest.raises(ValueError, match="existing files"):
        runner.run(write_config(tmp_path, config), "student")
    assert not FakeCifar10.calls


def test_cifar100_legacy_split_hash_is_unchanged():
    # Captured from origin/main 9c876db before extracting the common helper.
    from src.data.cifar100 import split_manifest as legacy_api
    manifest = legacy_api(list(range(100)) * 10, 0.1, 42)
    assert manifest["sha256"] == "bc174e5a7b87a2974bf1b5635b9209d568e76c5f07eab3c30fade5c0edf0e70d"
