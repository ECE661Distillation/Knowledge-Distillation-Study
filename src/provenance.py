"""Hash training implementation files, excluding documentation and outputs."""
import hashlib
from pathlib import Path


def training_code_digest():
    root = Path(__file__).resolve().parent.parent
    names = ["scripts/run_cifar100.py", "src/train.py", "src/evaluate.py", "src/utils.py",
             "src/checkpoint.py", "src/provenance.py", "src/teacher.py", "src/models/resnet.py",
             "src/data/cifar100.py", "src/losses/kd.py", "src/losses/dkd.py", "src/losses/objective.py",
             "scripts/__init__.py", "src/__init__.py", "src/models/__init__.py",
             "src/data/__init__.py", "src/losses/__init__.py"]
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0")
        digest.update((root / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
