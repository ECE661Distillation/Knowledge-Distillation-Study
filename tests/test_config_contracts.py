"""Reject silently ignored configuration fields without starting training."""
import pytest
from scripts.run_cifar100 import validate_config as validate_cifar100
from scripts.run_cifar10 import validate_config as validate_cifar10
from experiments.mnist.run import _validate as validate_mnist
from src.utils import load_config


@pytest.mark.parametrize("dataset,validator", [("cifar10", validate_cifar10), ("cifar100", validate_cifar100)])
@pytest.mark.parametrize("section,key", [
    (None, "seed_typo"), ("dataset", "subset_seed"), ("training", "learning_rate"),
    ("optimizer", "lr"), ("scheduler", "milestones"), ("pilot", "train_steps"),
])
def test_unknown_cifar_fields_are_not_silently_ignored(dataset, validator, section, key):
    path = f"configs/{dataset}/{'ce_pilot' if dataset == 'cifar10' else 'baseline_pilot'}.yaml"
    config = load_config(path)
    if section is None:
        target = config
    elif section in ("optimizer", "scheduler"):
        target = config["training"][section]
    else:
        target = config[section]
    target[key] = 1
    with pytest.raises(ValueError, match="Unknown .* fields"):
        validator(config)


@pytest.mark.parametrize("field", ["teacher_fraction", "student_fraction"])
def test_boolean_data_fractions_are_rejected(field):
    config = load_config("configs/cifar10/ce_pilot.yaml")
    config["dataset"][field] = True
    with pytest.raises(ValueError, match=field):
        validate_cifar10(config)


def test_cifar10_reference_matches_schema_after_explicit_settings():
    config = load_config("configs/cifar10/baseline_reference.yaml")
    with pytest.raises(ValueError):
        validate_cifar10(config)
    config["seed"] = 42
    config["dataset"].update(validation_fraction=0.1, split_seed=42,
                              preprocessing={"mean": [0.5]*3, "std": [0.5]*3, "augment": True})
    config["training"].update(batch_size=4, epochs=2,
        optimizer={"name": "sgd", "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0},
        scheduler={"name": "none"})
    with pytest.raises(ValueError, match="Agree baseline"):
        validate_cifar10(config)
    # Test fixture only: does not approve or run a real research configuration.
    config["status"] = "agreed"
    validate_cifar10(config)


@pytest.mark.parametrize("filename", ["debug", "week1"])
def test_mnist_classification_must_match_purpose(filename):
    config = load_config(f"configs/mnist/{filename}.yaml")
    config["result_classification"] = "formal"
    with pytest.raises(ValueError, match="result_classification"):
        validate_mnist(config)


@pytest.mark.parametrize("section,key", [(None, "seed_typo"), ("dataset", "subset_seed"),
    ("model", "dropout"), ("training", "lr"), ("optimizer", "momentum"), ("debug", "max_steps")])
def test_unknown_mnist_fields_are_not_silently_ignored(section, key):
    config = load_config("configs/mnist/debug.yaml")
    target = config if section is None else config["training"]["optimizer"] if section == "optimizer" else config[section]
    target[key] = 1
    with pytest.raises(ValueError, match="Unknown .* fields"):
        validate_mnist(config)


@pytest.mark.parametrize("field", ["seed", "split_seed"])
def test_mnist_boolean_seeds_are_rejected(field):
    config = load_config("configs/mnist/debug.yaml")
    target = config if field == "seed" else config["dataset"]
    target[field] = True
    with pytest.raises(ValueError, match=field):
        validate_mnist(config)


@pytest.mark.parametrize("section", ["dataset", "training", "optimizer", "scheduler", "preprocessing", "loss", "pilot"])
def test_malformed_cifar_sections_raise_clear_validation_errors(section):
    config = load_config("configs/cifar10/ce_pilot.yaml")
    parent = config["training"] if section in ("optimizer", "scheduler") else config["dataset"] if section == "preprocessing" else config
    parent[section] = None
    with pytest.raises(ValueError, match="mapping"):
        validate_cifar10(config)
