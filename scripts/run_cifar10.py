"""CIFAR-10 reverse KD entry point; reuse shared CIFAR run orchestration."""
import argparse
from scripts.run_cifar100 import run as _run, validate_config as _validate_config


def validate_config(config):
    return _validate_config(config, dataset_name="cifar10")


def run(config_path, role, *, download=False, resume=None, stop_after_epoch=None):
    return _run(config_path, role, download=download, resume=resume,
                stop_after_epoch=stop_after_epoch, dataset_name="cifar10")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=("teacher", "student"), required=True)
    parser.add_argument("--download", action="store_true", help="Explicitly download CIFAR-10")
    parser.add_argument("--resume", help="Epoch-boundary last.pt; configuration must match")
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    try:
        run(args.config, args.role, download=args.download, resume=args.resume,
            stop_after_epoch=args.stop_after_epoch)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
