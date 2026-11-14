# Yanpei — MNIST preliminary pilots

## Historical preliminary results

The following 10-epoch, seed-42 runs completed on 2026-10-27. All are
**preliminary/pilot results**, not team-finalized formal experiments.
Metrics are best accuracy on the fixed 6,000-example validation set.
The official 10,000-example test set has not been evaluated.

| Preliminary method | Validation accuracy | Best epoch | Parameters |
|---|---:|---:|---:|
| Student supervised pilot | 98.2333% | 8 | 328,810 |
| Teacher supervised pilot | 98.4333% | 9 | 2,395,210 |
| Classical KD pilot | 98.2500% | 10 | 328,810 |

KD adds one correct validation example (+0.0167 percentage points).
One seed does not establish a stable benefit. No parameter search was run.

Small summaries: [CSV](../../results/mnist_pilot_s42_20261027.csv) and
[historical provenance/model manifest](../../results/mnist_pilot_s42_20261027_manifest.json).
文件已按用途与日期重命名；历史 CSV/manifest 内的 `configs/mnist/week1.yaml`、旧运行路径和校验值保持原样，表示当时真实来源。当前对应配置是 `configs/mnist/pilot.yaml`，配置内容未变。不要据此重命名已有运行目录或重写历史来源。

All CSV rows are preliminary; accuracy is a fraction. FLOPs count only
linear forward work at two FLOPs per MAC, excluding bias, activations,
dropout and training.

## Shared implementation after review

The MNIST runner now uses `src.losses.objective.StudentObjective`, which
calls shared `src/losses/kd.py`, and the shared
`train_epoch(..., teacher=teacher)` interface. The duplicated
`experiments/mnist/kd.py` implementation and adapter were removed.
Shared modules from PR #4 are reused without changes.

The historical metrics above came from the previous MNIST-local adapter;
they have not been rerun with this integration. The manifest retains
the original implementation/config fingerprints and source-snapshot paths.
Integration is checked separately with synthetic CPU fixtures.

The runner no longer restricts the current branch. It can run on main or
member branches after integration and records the actual branch in
provenance. This change does not authorize an agent to edit or train on
main: Yanpei's development work remains on `yanpei-dev`.

## Pilot configuration

`configs/mnist/pilot.yaml` is `purpose: pilot`, `status: provisional`,
`result_classification: preliminary`, and `formal_result: false`.
Formal settings will be agreed jointly by the team before full research
experiments. This runner rejects formal classifications rather than
inferring formal status from epoch count or dataset size.

The retained numerical pilot setup is:
54,000 training / 6,000 validation samples; stratified split seed 42;
ToTensor [0,1], no augmentation; Adam lr 0.001, weight decay 0,
batch size 128, ten epochs, no scheduler; training/shuffle seed 42;
CPU with two threads.

Student: 784→300→300→10, ReLU, no dropout.
Teacher: 784→1200→1200→10, ReLU and dropout 0.5 after each hidden
activation. Both return logits; the original smoke MLP is preserved.

KD uses explicit shared-objective settings: CE weight 0.5, KD weight 0.5,
T=4, warmup_epochs=0. Shared `kd_loss` already includes T squared:
`L = 0.5 * CE + 0.5 * T² KL(teacher || student)`.
Do not multiply by T squared again. The shared trainer handles frozen
teacher eval/no-grad; only student parameters enter the optimizer.

References: [Hinton et al., section 2](https://arxiv.org/abs/1503.02531),
[shared interface documentation](../../docs/architecture.md).

## Reproduction and validation

Use the existing pinned `ece661-kd` environment from the repository root.
Completed pilots should not be repeated automatically.

```sh
python -m pytest -q -p no:cacheprovider
python -m experiments.mnist.run --config configs/mnist/debug.yaml
python -m experiments.mnist.run --config configs/mnist/pilot.yaml --methods student teacher
python -m experiments.mnist.run --config configs/mnist/pilot.yaml --methods kd --teacher-run "outputs/BASELINE_RUN_ID"
```

Replace BASELINE_RUN_ID with the directory from the new baseline stage.
Fresh checkouts require a separately approved MNIST download and split
creation via `src.data.mnist.load_mnist_datasets(download=True, ...)`.
Reuse the fixed data settings and verify the split fingerprint in the
manifest. The runner disables downloads; the shared example template
remains unchanged.

Debug checks stay bounded to 1,024 examples, two epochs and 120 seconds
per method. Preliminary pilots require the full 54,000/6,000 split and
are capped at ten epochs / 30 minutes per method. Official test data is
never evaluated by this entry point.

The original PR #4 integration review recorded **122 passing tests**; the current suite may contain additional tests.
Synthetic tests exercise shared KD value/gradient conventions, frozen
teachers, staged checkpoint reuse and split verification, branch-independent
execution/provenance, validation CE reporting, and non-formal labels for
all three methods. Tests simulate other branch names without switching the
actual working branch. No full-data training was rerun during this review.

## Artifact provenance and limitations

Full historical report/curves: `outputs/mnist-week1-report-s42-20261027/`.
Weights, full indices, logs and source snapshots stay ignored by Git.
Private model sharing has not been configured.

A review correction on 2026-10-29 supersedes the previous automatic
formal labels. Original JSON metadata was archived locally before
correction. Accuracy values, weights/checksums, training CSVs and source
snapshots are unchanged. Historical checkpoint binaries/source snapshots
retain their original configuration fields; those old formal flags are
superseded by the preliminary classification in the small manifest.

Runs used base HEAD 516da35 plus uncommitted source. That historical HEAD
alone does not reproduce them. Checkpoints contain weights/config without
optimizer/RNG resume. Separate KD expects locally generated baseline
metadata; moving original archives requires resolving their local paths.

No course key, SSH, TPU, paid API or cloud budget was used in the historical integration.

## Temperature and missing-class studies

Current work follows NK's PR #9 README, Near-Term Action Items (November 5–9):
implementation and initial comparisons this week; complete first-pass MNIST
results target November 16. Shared KD integration is already complete in PR #6.
Work stays on `yanpei-dev`; commit requires Yanpei's confirmation.

`experiments/mnist/study.py` reuses the existing pilot trainer and shared
`StudentObjective`; it does not change shared training/model/loss interfaces.
The study configs reference the existing debug/pilot configs, preserving their
split, seeds, CE/KD weights, optimizer, epoch limits and preliminary labels.
Formal mode and official-test evaluation remain separate, unimplemented work.

- Temperature: fresh matched CE student and KD students at T=1/4/8/20,
  all using the same frozen teacher and full training portion.
- Missing class: a local CPU generator with `selection_seed: 42` selects digit
  **2** before looking at results. Both CE and KD students receive the identical
  training subset with every 2 removed, preserve ten outputs, and are evaluated
  on the unchanged ten-class validation set. The teacher retains all classes
  from the full training portion; its soft targets are queried only on images
  available to the student. No extra labeled or unlabeled images are used.
- Missing-class KD uses fixed T=4, CE/KD=0.5/0.5, chosen independently of the
  sweep results. These are provisional pilot choices, not team-finalized
  research settings or a guarantee of reproducing the paper's exact protocol.
- Students share initial weights and shuffle seed. Within each comparison they
  share data order, batch size and epochs. Full versus restricted training has
  fewer optimizer steps for the restricted subset; their accuracy difference
  is not a controlled KD-versus-CE comparison. Gains use the matching CE subset.

From the repository root, in the existing `ece661-kd` environment:

```sh
# Bounded real-data wiring check: 512 train / 256 validation, two epochs.
python -m experiments.mnist.study --config configs/mnist/study_debug.yaml

# Preliminary full-split comparisons; reuse a verified existing teacher.
python -m experiments.mnist.study --config configs/mnist/study_pilot.yaml --teacher-run outputs/BASELINE_RUN_ID

# Optional individual stage; same data/teacher verification applies.
python -m experiments.mnist.study --config configs/mnist/study_pilot.yaml --teacher-run outputs/BASELINE_RUN_ID --stages missing_class
```

`BASELINE_RUN_ID` must contain both original supervised baselines and their
metadata. Teacher reuse checks configuration, checkpoint hash, split fingerprint,
exact train/validation indices, and re-evaluated validation accuracy. Without
`--teacher-run`, a new full-training-portion teacher is trained once. Historical
pilot/checkpoint files are never rewritten. Fresh runs use unique directories.

To repeat the study with student seed 43 and the same seed-42 teacher, make
local copies of the study and base YAML files. Point the study copy's
`base_config` to the base copy, and set the base copy's `seed` to 43. Retain
`dataset.split_seed` and `missing_class.selection_seed`. Run:

```sh
python -m experiments.mnist.study --config outputs/study_seed43.yaml \
  --teacher-run outputs/BASELINE_RUN_ID --teacher-seed 42
```

`--teacher-seed` must match the teacher's saved configuration and checkpoint.
When omitted, teacher reuse expects the configured student seed. Each study
records `teacher_seed` and `student_seed` separately. Within a run, the CE and
KD students still share the same initialization and shuffle seed.

Each study saves `accuracy.csv` (accuracy fractions, matched CE gains in percentage
points), `per_class.csv`, per-condition histories and confusion matrices (true
rows, predicted columns), the exact data-access indices/hashes, teacher identity,
source/config snapshots and Git/device provenance. Selection uses best overall
validation accuracy, earliest tie. Omitted-class metrics are taken at that same
checkpoint, not selected independently. Each run uses one student seed and
produces debug/preliminary results. The official test set is not evaluated.

Plot saved results with a Python interpreter that already has matplotlib:

```sh
python -m experiments.mnist.report outputs/STUDY_RUN_ID
```

The plotter reads saved JSON/CSV only and needs no PyTorch, images or checkpoints.
It creates PNG/PDF curves, a temperature comparison and missing-class confusion
plots in a new `figures/` directory. It refuses to overwrite existing figures.
Matplotlib is optional and not added to the pinned team training environment;
a separate existing plotting interpreter may be used. No package installation
is performed by either entry point. Outputs, figures and weights remain ignored.

### Local preliminary comparison — November 6, 2026

One seed (42), ten epochs per student, CPU with two threads. The teacher
checkpoint from the October 27 baselines was reused after hash/data-access
checks and complete validation re-evaluation (98.4333%). Full-data students
used 54,000 training examples; missing-2 students used 48,638, removing all
5,362 training examples labeled 2. Validation remained 6,000 examples,
including 596 examples of digit 2.

| Condition | Overall validation accuracy | Digit-2 validation accuracy |
|---|---:|---:|
| Full-data CE | 98.2333% | 97.9866% |
| Full-data KD, T=1 | 98.3833% | 98.3221% |
| Full-data KD, T=4 | 98.3667% | 96.8121% |
| Full-data KD, T=8 | 98.2167% | 97.4832% |
| Full-data KD, T=20 | 98.2167% | 97.9866% |
| Missing-2 CE | 88.5667% | 0.0000% |
| Missing-2 KD, T=4 | 96.4667% | 78.6913% |

T=1 led this single-seed temperature pilot by 0.15 percentage points over
matched CE; that small difference does not establish a stable temperature
ranking or KD benefit. Missing-2 KD improved overall accuracy by 7.9 percentage
points over restricted-data CE, with 469/596 omitted-class examples correct.
This supports knowledge transfer under this particular pilot setup; it is not
an exact reproduction claim or a multi-seed conclusion.

Full/restricted students completed 4,220/3,800 optimizer steps respectively.
Compare KD to its matching CE baseline; do not attribute full-versus-restricted
differences solely to distillation. Checkpoints were selected by overall
validation accuracy, not omitted-class accuracy.

Local artifacts: `outputs/mnist-study-pilot-s42-20261106T205527359355-0500/` (tables, histories, source/config snapshots,
`data_access.json`, `provenance.json`, `summary.json`, and PNG/PDF figures).
The source was main-base `88f073d` plus the uncommitted MNIST files captured
in that run; HEAD alone does not reproduce it. Historical pilots/checkpoints
remain unchanged. Official test data has not been evaluated.

The [multi-seed preliminary results](../../results/mnist_temperature_and_missing_class.pdf) combine this pilot with student seeds 43 and 44, using the same teacher checkpoint and validation split.
