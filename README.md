# ECE 661 — Knowledge Distillation Study

Team: Ke Ning, Zhonghan Dai (DZH), Yanpei Yu (YYP).
Study classical KD and DKD through MNIST, reverse KD on CIFAR-10, component ablations on CIFAR-100, and reduced student data.

## Quick start (Mac / Linux)
Use Python 3.11. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) and [MPS availability guide](https://docs.pytorch.org/docs/stable/notes/mps.html) for platform requirements. Install it first if `python3.11` is unavailable.
```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.check_environment
python -m pytest -q
python -m scripts.smoke
```
The smoke test uses synthetic CPU data, performs training/evaluation and a temporary checkpoint round trip, and downloads nothing. Run commands from the repository root. Dependency ranges are compatibility bounds, not a reproducibility lock: record `pip freeze` with each real run. Tests currently need only torch, PyYAML and pytest; torchvision supports future datasets.

## Layout and status
- `src/`: shared MLP, training, evaluation, configuration and checkpoint utilities; `data/` and `losses/` are future implementations.
- `configs/`: working synthetic smoke config and provisional research templates.
- `experiments/`: MNIST (YYP), reverse KD (Ke), DKD (Ke + DZH), reduced data (team).
- `scripts/`, `tests/`: verification and fast tests.
- `docs/`: [architecture](docs/architecture.md), [protocol](docs/experiment_protocol.md), [Git tutorial](docs/git_workflow.md).
- `data/`, `checkpoints/`, `outputs/`: ignored local artifacts. `results/`: small reviewed summaries only.

Only synthetic supervised training is implemented. Research configs are design templates, not executable pipelines; ResNets, dataset loaders, KD/DKD, schedules and full experiment runners remain to implement. MLP defaults are examples, not agreed research architecture.

See [CONTRIBUTING.md](CONTRIBUTING.md) before changing shared code. CPU is the default; `choose_device("auto")` can select CUDA/MPS. Real runners must move both model and batches to the selected device and verify operation compatibility. MPS is optional, never required.

Proposal and instructor PDFs were unavailable during setup; project scope comes from the supplied setup brief. Dates from that brief: poster December 9, 2026; report December 11, 2026; verify against course announcements.

CI activation pending: the current GitHub OAuth credential lacks workflow scope. The workflow is preserved at docs/github-actions-tests.yml.example. With an authorized credential, copy it to .github/workflows/tests.yml and commit it in a PR; until then tests must be run locally.
