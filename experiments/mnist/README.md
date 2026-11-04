# Yanpei — MNIST preliminary pilots

## Next stage: formal study and final presentation

YYP's tasks **YYP-01/02/03/04** and acceptance criteria are in the [shared final plan](../../docs/final_plan.md). Keep historical results below unchanged. First add a reviewed formal workflow while retaining bounded debug/pilot behavior; the current runner rejects formal labels, so changing YAML status alone does not implement formal experiments.

Rerun teacher/student CE and KD with the current shared implementation, compare T=1/4/8/20 under fixed weights/budget, and implement a missing-class CE/KD control with explicit teacher/student data-access manifests. Deliver all conditions for one paired seed before additional repeats; target three. Report full-class and omitted-class metrics and a confusion matrix. Connect MNIST to DZH's shared final-evaluation interface; select settings/checkpoints using validation, then evaluate frozen models on the full official test set. Supply sourced tables, curves and presentation material, and coordinate the team's result format. Protocol decisions, dates and status live only in the shared plan; usage stays here.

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

Temperature sweeps and Missing-class work remain later PRs. No course key,
SSH, TPU, paid API or cloud budget was used in this integration.
