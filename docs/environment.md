# Team Conda environment

Canonical files: environment.yml pins Python 3.11.15 and pip 26.0.1; requirements.txt pins the previously tested Python package set including indirect dependencies. Conda installs Python/pip, then pip installs the project packages. Use conda-forge only for the Conda solve. This follows [Conda environment guidance](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html) and [PyTorch pip installation](https://pytorch.org/get-started/locally/).

Create once, from the repository root:
```sh
conda env create -f environment.yml
conda activate ece661-kd
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```
For later sessions, only activate the environment. In VS Code/Cursor/Codex select the Python interpreter inside the ece661-kd Conda environment. If `conda activate` is unavailable, run `conda init zsh`, reopen Terminal, and try again. Exit old .venv sessions with `deactivate` before activating Conda.

After pulling a dependency change, create a fresh environment under a new name to avoid stale packages:
```sh
conda env create -n ece661-kd-check -f environment.yml
conda run -n ece661-kd-check python -m pytest -q
```
Coordinate upgrades in a PR, update pins, recreate and run all checks. Do not independently upgrade torch/torchvision or install project packages into base. Save `python -m pip freeze` and `conda list --explicit` under the ignored run output directory for research runs.

The shared package set is validated on Apple Silicon macOS 14 or newer (arm64). Identical package versions do not freeze Conda native libraries/builds and do not guarantee identical numerical results across devices. The macOS arm64 explicit lock records the tested native Conda packages; recreate with `conda create -n ece661-kd --file locks/conda-osx-arm64.explicit.txt`, then `conda run -n ece661-kd python -m pip install -r requirements.txt`. It is only for osx-arm64. Intel Macs need a separately reviewed compatible PyTorch set; do not silently substitute versions. Linux/CUDA also needs a separate tested environment, especially GPU runtime packages.

No datasets, experiment settings or existing environments are changed by creating this environment.

Validation records (2026-10-26/27): the initial setup passed 3 CPU tests/smoke; the shared CIFAR-100 implementation later passed all 72 tests, dependency checks and bounded MPS CE/KD/DKD checks. Python/package pins and all 17 native Conda archives matched. See [evidence](../results/team_environment_recheck_20261026.json); per-experiment status is kept in the [CIFAR-100 guide](cifar100_week1.md).
