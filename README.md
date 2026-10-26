# ECE 661 — Knowledge Distillation Study

Team: Ke Ning, Zhonghan Dai (DZH), Yanpei Yu (YYP).
Study classical KD and DKD through MNIST, reverse KD on CIFAR-10, component ablations on CIFAR-100, and reduced student data.

## Quick start (Mac / Linux)
Python 3.11 is recommended; the CIFAR-100 first-week work was also tested with Python 3.12.14. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) and [MPS availability guide](https://docs.pytorch.org/docs/stable/notes/mps.html) for platform requirements.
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
- `src/`: shared MLP, CIFAR x4 ResNets, training/evaluation, CIFAR-100 splits, KD/DKD terms, profiling and checkpoint utilities.
- `configs/`: working synthetic smoke and bounded CIFAR-100 pilot configs, plus provisional research templates.
- `experiments/`: MNIST (YYP), reverse KD (Ke), DKD (Ke + DZH), reduced data (team).
- `scripts/`, `tests/`: verification and fast tests.
- `docs/`: [architecture](docs/architecture.md), [protocol](docs/experiment_protocol.md), [Git tutorial](docs/git_workflow.md).
- `data/`, `checkpoints/`, `outputs/`: ignored local artifacts. `results/`: small reviewed summaries only.

Synthetic smoke tests and configuration-driven CIFAR-100 CE/KD/DKD/component training are implemented, including explicit warmup, teacher provenance checks and guarded resume. Start with the [local compute checks](docs/compute_preflight.md) or [bounded pilot](experiments/dkd/README.md). Full baselines require agreed settings and distillation requires an appropriate teacher manifest. Development checks do not produce final research results. MNIST/CIFAR-10 research pipelines, reduced-data runs and final test evaluation remain to implement. CUDA requires a target-machine preflight; TPU is not supported by this runner. The original `example.yaml` files remain design templates.

See [CONTRIBUTING.md](CONTRIBUTING.md) before changing shared code. CPU is the default; `choose_device("auto")` can select CUDA/MPS. Real runners must move both model and batches to the selected device and verify operation compatibility. MPS is optional, never required.

The first-week CIFAR-100 work was checked against the supplied team proposal (pp. 2-4), official Topic List (p. 7) and Project Guidelines. See [scope, references and remaining work](docs/cifar100_week1.md). Poster: December 9, 2026. The setup brief gives December 11 for the report; that report date was not found in the supplied Guidelines and still needs course confirmation.

CI activation pending: the current GitHub OAuth credential lacks workflow scope. The workflow is preserved at docs/github-actions-tests.yml.example. With an authorized credential, copy it to .github/workflows/tests.yml and commit it in a PR; until then tests must be run locally.
