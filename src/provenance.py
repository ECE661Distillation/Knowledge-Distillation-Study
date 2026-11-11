"""Hash training implementation files, excluding documentation and outputs."""
import hashlib
from pathlib import Path


def training_code_digest(dataset="cifar100"):
    root = Path(__file__).resolve().parent.parent
    names = ["scripts/run_cifar100.py", "src/train.py", "src/evaluate.py", "src/utils.py",
             "src/checkpoint.py", "src/provenance.py", "src/teacher.py", "src/models/resnet.py",
             "src/data/cifar100.py", "src/losses/kd.py", "src/losses/dkd.py", "src/losses/objective.py",
             "scripts/__init__.py", "src/__init__.py", "src/models/__init__.py",
             "src/data/__init__.py", "src/losses/__init__.py"]
    names.extend(("src/data/splits.py", "src/accelerator.py"))
    if dataset == "cifar10":
        names = [name for name in names if name not in ("src/data/cifar100.py", "src/models/resnet.py")]
        names.extend(("scripts/run_cifar10.py", "src/data/cifar10.py", "src/models/cifar_resnet.py"))
    elif dataset != "cifar100":
        raise ValueError("Unsupported training digest dataset")
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0")
        digest.update((root / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
