import json
import random
from pathlib import Path
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset, TensorDataset
from scripts import run_cifar100 as runner
from src.checkpoint import load_training_state, save_training_state
from src.data.cifar100 import cifar100_training_sets, save_manifest, split_manifest
from src.models import resnet8x4, resnet32x4
from src.profiling import model_cost
from src.train import train_epoch
from src.utils import load_config, seed_everything, sha256_file


@pytest.fixture(autouse=True)
def small_cpu_thread_count():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("factory,parameters", [
    # Verified against MDistiller a08d46f with num_classes=100.
    (resnet8x4, 1233540), (resnet32x4, 7433860),
])
def test_cifar_architecture_forward_backward(factory, parameters):
    model = factory()
    assert sum(p.numel() for p in model.parameters()) == parameters
    logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 100)
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 99])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="32, 32"):
        model(torch.zeros(2, 3, 224, 224))


def test_stratified_split_is_complete_fixed_and_disjoint(tmp_path):
    targets = list(range(100)) * 500
    state = random.getstate()
    manifest = split_manifest(targets, 0.1, 42)
    assert random.getstate() == state
    assert manifest == split_manifest(targets, 0.1, 42)
    assert manifest["sha256"] != split_manifest(targets, 0.1, 43)["sha256"]
    training, validation = set(manifest["train_indices"]), set(manifest["validation_indices"])
    assert not training & validation
    assert training | validation == set(range(50000))
    assert len(training) == 45000 and len(validation) == 5000
    for label in range(100):
        assert sum(targets[i] == label for i in validation) == 50
    path = tmp_path / "split.json"
    save_manifest(path, manifest)
    save_manifest(path, manifest)
    with pytest.raises(ValueError, match="Existing split differs"):
        save_manifest(path, split_manifest(targets, 0.2, 42))


@pytest.mark.parametrize("fraction", [None, 0, 1, -0.1, float("nan")])
def test_invalid_splits_are_rejected(fraction):
    with pytest.raises(ValueError):
        split_manifest([0] * 10, fraction, 42)


def test_validation_transform_and_no_test_set_access(monkeypatch, tmp_path):
    from torchvision import datasets
    calls = []

    class FakeCIFAR:
        def __init__(self, root, train, download, transform):
            calls.append((train, download))
            self.targets = list(range(3)) * 10
            self.transform = transform

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, index):
            return self.transform(Image.new("RGB", (32, 32), (index, 20, 30))), self.targets[index]

    monkeypatch.setattr(datasets, "CIFAR100", FakeCIFAR)
    training, validation, manifest = cifar100_training_sets(tmp_path, 0.2, 42)
    assert calls == [(True, False)]
    assert len(training) == 24 and len(validation) == 6
    assert len(training.dataset.transform.transforms) == 4
    assert len(validation.dataset.transform.transforms) == 2
    assert torch.equal(validation[0][0], validation[0][0])
    assert manifest["source"] == "official_training_set"


def test_training_checkpoint_replays_next_epoch_and_guards_split(tmp_path):
    seed_everything(123)
    data = TensorDataset(torch.arange(60).float().reshape(15, 4) / 60,
                         torch.arange(15) % 3)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Dropout(0.2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1], gamma=0.1)
    generator = torch.Generator().manual_seed(123)
    loader = DataLoader(data, batch_size=5, shuffle=True, generator=generator)
    loss_fn = torch.nn.CrossEntropyLoss()
    train_epoch(model, loader, optimizer, loss_fn)
    scheduler.step()
    path = tmp_path / "last.pt"
    identity = {"split_sha256": "same-split", "role": "student", "config": {"epochs": 2}}
    save_training_state(path, model, optimizer, scheduler, generator, **identity, epoch=1)
    expected_loss = train_epoch(model, loader, optimizer, loss_fn)
    expected_parameters = [p.detach().clone() for p in model.parameters()]
    expected_random = (random.random(), torch.rand(1))
    restored = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Dropout(0.2))
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.1, momentum=0.9)
    restored_scheduler = torch.optim.lr_scheduler.MultiStepLR(restored_optimizer, [1], gamma=0.1)
    restored_generator = torch.Generator()
    with pytest.raises(ValueError, match="split_sha256"):
        load_training_state(path, restored, restored_optimizer, restored_scheduler,
                            restored_generator, expected={"split_sha256": "wrong-split"})
    metadata = load_training_state(path, restored, restored_optimizer, restored_scheduler,
                                   restored_generator, expected=identity)
    assert metadata["epoch"] == 1
    restored_loader = DataLoader(data, batch_size=5, shuffle=True, generator=restored_generator)
    actual_loss = train_epoch(restored, restored_loader, restored_optimizer, loss_fn)
    assert actual_loss == expected_loss
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for actual, expected in zip(restored.parameters(), expected_parameters):
        assert torch.equal(actual, expected)
    assert random.random() == expected_random[0]
    assert torch.equal(torch.rand(1), expected_random[1])


def test_pilot_records_provenance_and_stays_bounded(monkeypatch, tmp_path):
    config = load_config("configs/cifar100/baseline_pilot.yaml")
    config["dataset"]["root"] = str(tmp_path / "data")
    config["output_directory"] = str(tmp_path / "outputs")
    config["device"] = "cpu"
    config["pilot"] = {"train_batches": 1, "validation_batches": 1}
    import yaml
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(config))
    targets = list(range(4)) * 4
    data = TensorDataset(torch.randn(16, 3, 32, 32), torch.tensor(targets))
    manifest = split_manifest(targets, 0.25, 42)

    def fake_sets(*args):
        assert args[-1] is False
        return (Subset(data, manifest["train_indices"]),
                Subset(data, manifest["validation_indices"]), manifest)

    monkeypatch.setattr(runner, "cifar100_training_sets", fake_sets)
    monkeypatch.setattr(runner, "resnet8x4", lambda: torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(3072, 100)))
    output = runner.run(path, "student")
    metadata = json.loads((output / "metadata.json").read_text())
    assert not metadata["is_research_result"] and not metadata["test_set_used"]
    assert metadata["split_sha256"] == manifest["sha256"]
    row = json.loads((output / "metrics.jsonl").read_text())
    assert row["training_examples"] == 4 and row["validation_examples"] == 4
    assert (output / "best.pt").is_file() and (output / "last.pt").is_file()
    assert (output / "environment.txt").is_file()


def test_reference_config_cannot_accidentally_launch_full_training():
    config = load_config("configs/cifar100/baseline_reference.yaml")
    with pytest.raises(ValueError, match="seed"):
        runner.validate_config(config)
    config["seed"] = config["dataset"]["split_seed"] = 42
    config["dataset"]["validation_fraction"] = 0.1
    with pytest.raises(ValueError, match="Agree baseline settings"):
        runner.validate_config(config)
    config["status"] = "agreed"
    runner.validate_config(config)


def test_candidate_baseline_requires_team_agreement_before_dataset_access(monkeypatch):
    path = "configs/cifar100/baseline_candidate.yaml"
    assert load_config(path)["status"] == "provisional"

    def unexpected_dataset(*args, **kwargs):
        pytest.fail("Provisional baselines must fail before dataset access")

    monkeypatch.setattr(runner, "cifar100_training_sets", unexpected_dataset)
    with pytest.raises(ValueError, match="Agree baseline settings"):
        runner.run(path, "teacher", download=True)


def test_flop_convention_and_model_modes_are_preserved():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 3), torch.nn.Flatten(),
                                torch.nn.Linear(1800, 5))
    model.train()
    model[0].eval()
    cost = model_cost(model)
    assert cost["parameters"] == 9061
    assert cost["conv_linear_macs"] == 57600  # 2*30*30*(3*3*3) + 1800*5
    assert cost["conv_linear_flops"] == 115200
    assert model.training and not model[0].training
    assert all(not module._forward_hooks for module in model.modules())


def test_runner_resume_matches_uninterrupted_baseline(monkeypatch, tmp_path):
    import yaml
    config = load_config("configs/cifar100/baseline_pilot.yaml")
    config.update(status="agreed", purpose="baseline", device="cpu",
                  output_directory=str(tmp_path / "outputs"))
    config["dataset"]["root"] = str(tmp_path / "data")
    config["training"]["epochs"] = 2
    config["training"]["optimizer"]["momentum"] = 0.9
    config["training"]["scheduler"] = {"name": "multistep", "milestones": [1], "gamma": 0.1}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    targets = list(range(4)) * 4
    data = TensorDataset(torch.randn(16, 3, 32, 32), torch.tensor(targets))
    manifest = split_manifest(targets, 0.25, 42)
    monkeypatch.setattr(runner, "cifar100_training_sets", lambda *args: (
        Subset(data, manifest["train_indices"]), Subset(data, manifest["validation_indices"]), manifest))
    monkeypatch.setattr(runner, "resnet8x4", lambda: torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(3072, 100), torch.nn.Dropout(0.1)))
    expected_run = runner.run(path, "student")
    original_train = runner.train_epoch
    calls = 0

    def interrupt_on_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated interruption")
        return original_train(*args, **kwargs)

    monkeypatch.setattr(runner, "train_epoch", interrupt_on_second_epoch)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        runner.run(path, "student")
    interrupted = next(p for p in (tmp_path / "outputs").iterdir() if p != expected_run)
    monkeypatch.setattr(runner, "train_epoch", original_train)
    resumed = runner.run(path, "student", resume=interrupted / "last.pt")
    expected = torch.load(expected_run / "last.pt", weights_only=True)
    actual = torch.load(resumed / "last.pt", weights_only=True)
    for name in expected["model"]:
        assert torch.equal(actual["model"][name], expected["model"][name])
    assert actual["scheduler"] == expected["scheduler"]
    assert actual["metadata"]["epoch"] == 2
    assert json.loads((resumed / "metadata.json").read_text())["start_epoch"] == 1


@pytest.fixture
def small_shared_pipeline(monkeypatch, tmp_path):
    config = load_config("configs/cifar100/baseline_pilot.yaml")
    config["dataset"].update(root=str(tmp_path / "data"), validation_fraction=0.25)
    config.update(device="cpu", output_directory=str(tmp_path / "outputs"))
    config["pilot"] = {"train_batches": 1, "validation_batches": 1}
    targets = list(range(4)) * 4
    dataset = TensorDataset(torch.randn(16, 3, 32, 32), torch.tensor(targets))
    manifest = split_manifest(targets, 0.25, 42)
    monkeypatch.setattr(runner, "cifar100_training_sets", lambda *args: (
        Subset(dataset, manifest["train_indices"]), Subset(dataset, manifest["validation_indices"]), manifest))

    def factory():
        return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 100))

    import src.teacher as teacher_module
    monkeypatch.setattr(runner, "resnet8x4", factory)
    monkeypatch.setattr(runner, "resnet32x4", factory)
    monkeypatch.setattr(teacher_module, "resnet32x4", factory)
    return config, tmp_path


@pytest.mark.parametrize("method", ["kd", "dkd", "tckd", "nckd"])
def test_distillation_runner_uses_manifest_and_records_components(small_shared_pipeline, method):
    import copy
    import yaml
    from src.utils import sha256_file
    config, directory = small_shared_pipeline
    path = directory / "teacher.yaml"
    path.write_text(yaml.safe_dump(config))
    teacher_run = runner.run(path, "teacher")
    original_sha = sha256_file(teacher_run / "best.pt")
    student = copy.deepcopy(config)
    student.update(teacher_checkpoint=str(teacher_run / "best.pt"),
                   teacher_manifest=str(teacher_run / "teacher_manifest.json"),
                   allow_unvalidated_teacher=True)
    student["loss"] = {"name": method, "ce_weight": 1.0, "temperature": 4., "warmup_epochs": 2}
    if method == "kd":
        student["loss"]["kd_weight"] = 0.9
    else:
        student["loss"].update(tckd_weight=0. if method == "nckd" else 1.,
                               nckd_weight=0. if method == "tckd" else 8.)
    path = directory / "student.yaml"
    path.write_text(yaml.safe_dump(student))
    output = runner.run(path, "student")
    row = json.loads((output / "metrics.jsonl").read_text())
    assert row["distillation_warmup_factor"] == 0.5
    assert row["loss_components"]["total"] == pytest.approx(row["loss"], rel=1e-5)
    assert row["validation_cross_entropy"] > 0
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["teacher_sha256"] == original_sha
    assert (output / "teacher_manifest_used.json").is_file()
    assert not metadata["is_research_result"]
    assert sha256_file(teacher_run / "best.pt") == original_sha


def test_development_stop_resume_and_changed_code_guard(small_shared_pipeline, monkeypatch):
    import yaml
    config, directory = small_shared_pipeline
    config["purpose"] = "development"
    config["training"]["epochs"] = 3
    path = directory / "dev.yaml"
    path.write_text(yaml.safe_dump(config))
    first = runner.run(path, "student", stop_after_epoch=1)
    summary = json.loads((first / "summary.json").read_text())
    assert summary["status"] == "stopped_at_epoch_boundary"
    row = json.loads((first / "metrics.jsonl").read_text())
    assert row["training_examples"] == 12  # Development ignores the old one-batch pilot cap.
    resumed = runner.run(path, "student", resume=first / "last.pt")
    assert [row["epoch"] for row in map(json.loads, (resumed / "metrics.jsonl").read_text().splitlines())] == [2, 3]
    assert json.loads((resumed / "summary.json").read_text())["status"] == "complete"
    monkeypatch.setattr(runner, "training_code_digest", lambda: "0" * 64)
    with pytest.raises(ValueError, match="training_code_sha256"):
        runner.run(path, "student", resume=first / "last.pt")


def test_distillation_resume_continues_warmup_at_the_original_epoch(small_shared_pipeline):
    import copy
    import yaml
    config, directory = small_shared_pipeline
    path = directory / "teacher.yaml"
    path.write_text(yaml.safe_dump(config))
    teacher_run = runner.run(path, "teacher")
    student = copy.deepcopy(config)
    student.update(purpose="development", teacher_checkpoint=str(teacher_run / "best.pt"),
                   teacher_manifest=str(teacher_run / "teacher_manifest.json"),
                   allow_unvalidated_teacher=True)
    student["training"]["epochs"] = 3
    student["loss"] = {"name": "dkd", "ce_weight": 1., "temperature": 4., "warmup_epochs": 3,
                       "tckd_weight": 1., "nckd_weight": 8.}
    path = directory / "student.yaml"
    path.write_text(yaml.safe_dump(student))
    first = runner.run(path, "student", stop_after_epoch=1)
    resumed = runner.run(path, "student", resume=first / "last.pt")
    rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [2, 3]
    assert [row["distillation_warmup_factor"] for row in rows] == pytest.approx([2 / 3, 1.])


@pytest.mark.parametrize("role", ["teacher", "student"])
@pytest.mark.parametrize("damage", ["missing", "corrupted"])
def test_resume_rejects_unusable_previous_best_before_training(
        small_shared_pipeline, monkeypatch, role, damage):
    import yaml
    config, directory = small_shared_pipeline
    config["purpose"] = "development"
    config["training"]["epochs"] = 2
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    first = runner.run(path, role, stop_after_epoch=1)
    best = first / "best.pt"
    if damage == "missing":
        best.unlink()
    else:
        best.write_bytes(b"corrupted checkpoint")
    previous_outputs = set((directory / "outputs").iterdir())

    def unexpected_training(*args, **kwargs):
        pytest.fail("Invalid best checkpoint must fail before training")

    monkeypatch.setattr(runner, "train_epoch", unexpected_training)
    message = "does not exist" if damage == "missing" else "SHA-256 mismatch"
    with pytest.raises(ValueError, match=message):
        runner.run(path, role, resume=first / "last.pt")
    assert set((directory / "outputs").iterdir()) == previous_outputs


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("damage", ["missing", "corrupted"])
def test_teacher_rechecks_best_before_final_manifest(
        small_shared_pipeline, monkeypatch, resumed, damage):
    import yaml
    config, directory = small_shared_pipeline
    config["purpose"] = "development"
    config["training"]["epochs"] = 2
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    # Keep epoch one's best even when the second epoch completes successfully.
    monkeypatch.setattr(runner, "evaluate", lambda *args: {
        "accuracy": 0.5, "cross_entropy": 4.0, "examples": 4})
    first = runner.run(path, "teacher", stop_after_epoch=1) if resumed else None
    original_save = runner.save_training_state

    def damage_best_after_final_state(*args, **metadata):
        original_save(*args, **metadata)
        if metadata["epoch"] == 2:
            best = Path(metadata["best_checkpoint"]["path"])
            if damage == "missing":
                best.unlink()
            else:
                best.write_bytes(b"corrupted after resume validation")

    monkeypatch.setattr(runner, "save_training_state", damage_best_after_final_state)
    message = "does not exist" if damage == "missing" else "SHA-256 mismatch"
    with pytest.raises(ValueError, match=message):
        runner.run(path, "teacher", resume=first / "last.pt" if resumed else None)
    failed = next(p for p in (directory / "outputs").iterdir() if p != first)
    assert torch.load(failed / "last.pt", weights_only=True)["metadata"]["epoch"] == 2
    manifest_path = failed / "teacher_manifest.json"
    if manifest_path.exists():
        assert not json.loads(manifest_path.read_text())["training_complete"]
    assert not (failed / "summary.json").exists()


def test_resumed_teacher_can_publish_valid_best_from_previous_directory(
        small_shared_pipeline, monkeypatch):
    import yaml
    config, directory = small_shared_pipeline
    config["purpose"] = "development"
    config["training"]["epochs"] = 2
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, "evaluate", lambda *args: {
        "accuracy": 0.5, "cross_entropy": 4.0, "examples": 4})
    first = runner.run(path, "teacher", stop_after_epoch=1)
    resumed = runner.run(path, "teacher", resume=first / "last.pt")
    manifest = json.loads((resumed / "teacher_manifest.json").read_text())
    assert manifest["training_complete"] and manifest["completed_epochs"] == 2
    assert manifest["best_epoch"] == 1
    assert manifest["checkpoint_path"] == str((first / "best.pt").resolve())
    assert manifest["checkpoint_sha256"] == sha256_file(first / "best.pt")
