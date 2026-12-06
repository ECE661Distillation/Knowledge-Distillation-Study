# Understanding Knowledge Transfer in Classical and Decoupled Knowledge Distillation

ECE 661, Fall 2026 · Yanpei Yu, Ke Ning, Zhonghan Dai

We study temperature and missing-class transfer on MNIST, reverse-capacity distillation on CIFAR-10, and target/non-target knowledge on CIFAR-100. This repository contains the source, training configurations, tests, compact result tables, and [LaTeX report](report/report.tex) ([PDF](report/report.pdf)).

## Results

All accuracies below use held-out validation data from the official training partitions. Official test sets were not used. Checkpoints are selected by best overall validation accuracy.

| Study | Comparison | Validation result |
| --- | --- | --- |
| MNIST, full student data | CE / KD T=4, three student seeds | 98.13 ± 0.09% / 98.33 ± 0.12% |
| MNIST, digit 2 excluded from student training | Digit-2 accuracy, CE / KD T=4 | 0.00% / 80.93 ± 2.36% |
| CIFAR-10, ResNet-20 → ResNet-56 | CE / KD, seed 42 | 93.36% / 93.28% |
| CIFAR-10, same teacher | CE / KD, seed 43 | 93.50% / 93.56% |
| CIFAR-100, ResNet-32×4 → ResNet-8×4 | CE / KD / TCKD / NCKD / Full DKD, seed 42 | 72.12% / 73.80% / 67.74% / 73.70% / 75.40% |

MNIST ± values are sample standard deviations conditional on one teacher and split. CIFAR-100 student rows use TPU; the earlier MPS CE baseline is retained as historical data. TCKD/NCKD use CE plus a unit-weight component; Full DKD uses α=1, β=8. All CIFAR-100 distillation uses T=4 and 20-epoch warmup. Component and CE/KD/DKD runs used separately validated BatchNorm repairs. See [result provenance and available files](results/README.md).

The optional 50% versus 100% CIFAR-100 student-data extension is not part of the reported results.

## Install and check

The pinned team environment was tested on Apple Silicon macOS with Python 3.11.15. TPU uses a separate environment; see [environment notes](docs/environment.md) and the [TPU guide](docs/cifar100.md).

```sh
git clone https://github.com/ECE661Distillation/Knowledge-Distillation-Study.git
cd Knowledge-Distillation-Study
conda env create -f environment.yml
conda activate ece661-kd
python -m scripts.check_environment
python -m pip check
python -m pytest -q
python -m scripts.smoke
```

Tests and the smoke check use synthetic data; they do not start formal training. Datasets are downloaded separately by the experiment runners when requested.

## Reproduce experiments

- **MNIST:** [commands and fixed-teacher study](experiments/mnist/README.md). Start with `configs/mnist/pilot.yaml` and `study_pilot.yaml`; their historical filenames are retained.
- **CIFAR-10:** [runner and teacher handoff](experiments/reverse_kd/README.md). Portable copies of the completed teacher/student seed-42 and paired student seed-43 configs are in `configs/artifact/cifar10_*.yaml`.
- **CIFAR-100:** [training, teacher verification, and TPU setup](docs/cifar100.md). Completed CE/KD/Full DKD settings are `configs/cifar100/student_ce_agreed_s42_tpu.yaml`, `kd_table1_agreed_s42_tpu.yaml`, and `full_dkd_agreed_s42_tpu.yaml`. Completed unit-weight ablations are in `configs/artifact/cifar100_student_{tckd,nckd}_s42.yaml`.

For example, after installing the dataset and training/verifying the teacher:

```sh
python -m scripts.run_cifar10 --config configs/artifact/cifar10_student_ce_s42.yaml --role student
python -m scripts.run_cifar10 --config configs/artifact/cifar10_student_kd_s42.yaml --role student
```

Portable configs preserve recorded run settings and relocate only output/checkpoint paths. They do not represent new experiments. Teachers must include both `best.pt` and `teacher_manifest.json` under `checkpoints/<dataset>/teacher-s42/`. Existing quality/hash checks remain active. Training takes substantial time and is not required to inspect the saved results.

Datasets, model weights, and complete raw logs are not distributed here. The repository supports training again and inspecting reported summaries; it does not provide immediate checkpoint-based evaluation. Historical result `config_path` values identify original run snapshots and may refer to local/group storage. Use the portable configs for a new run.

## Report

The report source, official NeurIPS style, vector figure, and figure-generation script are under `report/`. Compile from that folder with `tectonic report.tex` (or upload the source and figure to Overleaf). Plot regeneration requires matplotlib, which is separate from the pinned training environment.

## Repository and team

| Path / member | Purpose / ownership |
| --- | --- |
| `src/`, `scripts/` | Shared models, data, losses, training, evaluation, entry points |
| `configs/`, `tests/` | Experiment settings and verification |
| `results/`, `report/` | Compact results and report |
| Yanpei Yu (`yanpei-dev`) | MNIST and per-class analysis |
| Ke Ning (`ke-dev`) | CIFAR-10 reverse KD and CIFAR-100 component ablations |
| Zhonghan Dai (`zhonghan-dev`) | CIFAR-100 teacher, CE/KD/Full DKD, teacher sharing |

Members share review, reproducibility, interpretation, report, and poster work. Continue on persistent personal branches and merge reviewed stages into `main`. See the [Git quick reference](docs/git_workflow.md), [contribution rules](CONTRIBUTING.md), and [architecture](docs/architecture.md). Git Graph is recommended for visualizing history; VS Code Source Control provides inline file diffs.

## Third-party code and licensing

The adapted mdistiller components retain their [MIT license notice](third_party/mdistiller.LICENSE). No repository-wide reuse license has yet been selected; public visibility alone does not grant a license for the team's original code. Data remain subject to their original dataset terms.
