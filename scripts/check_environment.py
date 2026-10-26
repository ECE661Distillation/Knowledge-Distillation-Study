"""Check team package pins and report available compute devices."""
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import torch
import torchvision
import yaml


def main():
    print("Python:", platform.python_version(), "Interpreter:", sys.executable)
    print("Platform:", platform.system(), platform.machine())
    print("PyTorch:", torch.__version__, "Torchvision:", torchvision.__version__)
    print("CPU: available; MPS:", torch.backends.mps.is_available(),
          "; CUDA:", torch.cuda.is_available())
    mismatches = []
    if platform.python_version() != "3.11.15":
        mismatches.append("Python must be 3.11.15")
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    for line in requirements.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        actual = version(name)
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, installed {actual}")
    if mismatches:
        raise SystemExit("Environment mismatch:\n" + "\n".join(mismatches))
    print("All team Python/package pins match.")


if __name__ == "__main__":
    main()
