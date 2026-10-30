import copy
import pytest
import torch
from scripts import run_cifar100 as runner
from src.evaluate import evaluate
from src.train import train_epoch
from src.utils import choose_device, load_checkpoint, load_config, save_checkpoint


class TrackingSGD(torch.optim.SGD):
    def __init__(self, parameters):
        super().__init__(parameters, lr=0.1)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_loss_stops_before_any_update_or_next_batch(value):
    model = torch.nn.Linear(2, 3)
    original = copy.deepcopy(model.state_dict())
    optimizer = TrackingSGD(model.parameters())
    visited = []

    def batches():
        for index in range(3):
            visited.append(index)
            yield torch.ones(2, 2), torch.tensor([0, 1])

    with pytest.raises(FloatingPointError, match="Non-finite loss at batch 1"):
        train_epoch(model, batches(), optimizer, lambda output, labels: output.sum() * value)
    assert optimizer.steps == 0 and visited == [0]
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in original.items())


@pytest.mark.parametrize("bad_gradient", [float("nan"), float("inf")])
def test_finite_loss_but_invalid_gradient_stops_before_update(bad_gradient):
    class BadBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.shape = value.shape
            return value.new_tensor(1.)

        @staticmethod
        def backward(ctx, gradient):
            return gradient.new_full(ctx.shape, bad_gradient)

    model = torch.nn.Linear(2, 3)
    original = copy.deepcopy(model.state_dict())
    optimizer = TrackingSGD(model.parameters())
    with pytest.raises(FloatingPointError, match="Non-finite gradient"):
        train_epoch(model, [(torch.ones(2, 2), torch.tensor([0, 1]))], optimizer,
                    lambda output, labels: BadBackward.apply(output))
    assert optimizer.steps == 0
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in original.items())


def test_missing_student_gradients_are_not_silently_accepted():
    model = torch.nn.Linear(2, 3)
    optimizer = TrackingSGD(model.parameters())
    with pytest.raises(RuntimeError, match="No student gradients"):
        train_epoch(model, [(torch.ones(2, 2), torch.tensor([0, 1]))], optimizer,
                    lambda output, labels: torch.ones((), requires_grad=True))
    assert optimizer.steps == 0


def test_guard_does_not_clip_or_change_valid_sgd_updates():
    torch.manual_seed(8)
    model = torch.nn.Linear(4, 3)
    reference = copy.deepcopy(model)
    inputs, targets = torch.randn(6, 4), torch.arange(6) % 3
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9)
    batches = [(inputs[:2], targets[:2]), (inputs[2:], targets[2:])]
    for images, labels in batches:
        reference_optimizer.zero_grad()
        torch.nn.functional.cross_entropy(reference(images), labels).backward()
        reference_optimizer.step()
    train_epoch(model, batches, optimizer, torch.nn.CrossEntropyLoss())
    assert all(torch.equal(actual, expected) for actual, expected in zip(model.parameters(), reference.parameters()))


def test_nonfinite_validation_cannot_be_saved_as_an_ordinary_accuracy():
    class InvalidClassifier(torch.nn.Module):
        def forward(self, inputs):
            return torch.full((len(inputs), 3), float("nan"))

    with pytest.raises(FloatingPointError, match="validation loss"):
        evaluate(InvalidClassifier(), [(torch.ones(2, 2), torch.tensor([0, 1]))])


def test_failed_best_checkpoint_write_preserves_previous_file(monkeypatch, tmp_path):
    model = torch.nn.Linear(2, 3)
    path = tmp_path / "best.pt"
    save_checkpoint(path, model, {"seed": 42})
    original = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="storage failure"):
        save_checkpoint(path, model, {"seed": 43})
    assert path.read_bytes() == original
    assert set(tmp_path.iterdir()) == {path}
    assert load_checkpoint(path, model) == {"seed": 42}


@pytest.mark.parametrize("device", ["tpu", "xla", "meta", "unknown"])
def test_unvalidated_backends_fail_explicitly(device):
    with pytest.raises(ValueError, match="Supported devices"):
        choose_device(device)


def test_cuda_request_never_silently_falls_back_to_cpu(monkeypatch, tmp_path):
    import yaml
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = load_config("configs/cifar100/cuda_smoke.yaml")
    path = tmp_path / "cuda.yaml"
    path.write_text(yaml.safe_dump(config))

    def unexpected_dataset(*args, **kwargs):
        pytest.fail("CUDA must be checked before download/dataset work")

    monkeypatch.setattr(runner, "cifar100_training_sets", unexpected_dataset)
    with pytest.raises(ValueError, match="CUDA unavailable"):
        runner.run(path, "student", download=True)


def test_cuda_index_and_auto_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert str(choose_device("auto")) == "cuda"
    assert str(choose_device("cuda:0")) == "cuda:0"
    with pytest.raises(ValueError, match="index"):
        choose_device("cuda:1")


def test_development_runs_are_bounded_without_claiming_team_agreement():
    config = load_config("configs/cifar100/student_development.yaml")
    runner.validate_config(config)
    assert config["status"] == "provisional"
    config["training"]["epochs"] = 6
    with pytest.raises(ValueError, match="five"):
        runner.validate_config(config)
