# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [CIFAR-100 guide](../../docs/cifar100.md) for config status, loss definitions, entry points, teacher handoff and evidence. The user confirmed joint agreement and authorized local seed-42 Teacher CE then Student CE on 2026-11-06; bounded development checks remain separate.

DZH's [week-two handoff](../../docs/cifar100.md#第二周dzh-与-nk-的对接) aligns
CE, NK's Table 1 KD control and Full DKD, and provides a recipient-side teacher
verification command. The approved CE configuration is baseline_agreed_s42.yaml;
both approved seed-42 CE runs have completed 240 epochs. Their best checkpoints
were reloaded on the full 5k validation split: teacher 78.52% (epoch 209), student
71.50% (epoch 189), with the recorded accuracy/CE reproduced exactly. The
[validated summary](../../results/cifar100_ce_validation_s42_20261107.csv) reports
validation accuracy, parameters and the documented inference-FLOPs convention.

The teacher's quality threshold is **not yet jointly agreed**. The user explicitly
asks NK to inspect this open item in PR #10. A local handoff package and KD/Full DKD
candidate configurations are prepared; candidates stay provisional and formal
launches remain blocked. Checkpoint integrity and numerical revalidation do not
grant quality approval. Actual private sharing and NK's recipient-side acceptance
are pending. No teacher weights or raw logs are uploaded to Git.

This delivers the week-two engineering/first-seed CE stage for review. NK's
roadmap schedules first complete five-condition comparisons for Nov 10–16;
formal KD/DKD and repetitions remain future work. Development timing runs are not
formal results. NK's component candidates from merged PR #9 are integrated below;
their mathematical definitions and provisional status are preserved.

## Ke: Table 1-style component comparison

The [paper §3.2/Table 1 and Appendix A.4](https://arxiv.org/pdf/2203.08679)
use unit weights for CE and each selected distillation loss. This differs from
Full DKD's tuned α=1, β=8 recipe. Let w(e)=min(e/20, 1), with epochs starting at 1:

| Condition | Config | Total objective |
| --- | --- | --- |
| Student CE | `baseline_candidate.yaml` | CE |
| Table 1-style classical KD | `kd_table1_candidate.yaml` | CE + w(e) × KD |
| Table 1-style TCKD-only | `tckd_candidate.yaml` | CE + w(e) × TCKD |
| Table 1-style NCKD-only | `nckd_candidate.yaml` | CE + w(e) × NCKD |
| Full DKD (unchanged) | `dkd_reference.yaml` | CE + w(e) × (TCKD + 8 × NCKD) |

All files are under `configs/cifar100/`. T=4; CE is never warmed up. The retained
20-epoch distillation warmup follows Appendix A.2's all-experiment setting;
A.4 specifies unit loss weights, not a separate warmup recipe. Confirm this
interpretation with DZH before training. The unit weights are reached at epoch 20;
these are not constant unit coefficients during warmup. `kd_reference.yaml`
remains the separate 0.1 CE + 0.9 KD, no-warmup recipe and is **not** the Table 1 control.

Do not call these deletion ablations of the β=8 objective: comparing unit NCKD
with Full DKD changes both the included components and the NCKD weight.
Classical KD retains its sample-dependent coupling:
KD = TCKD + (1 - teacher target probability) × NCKD. Every term includes T²
and a batch mean exactly once. Independent 100-class tests check loss and student
gradients before/at/after the warmup boundary; teachers remain detached.

This is a Table 1-style study, **not exact reproduction**. We propose ResNet32×4 →
ResNet8×4, 240 epochs, SGD (batch 64, lr 0.05, momentum 0.9, weight decay 5e-4),
LR ×0.1 after epochs 150/180/210. The [authors' recipe](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/configs/cifar100/dkd/res32x4_res8x4.yaml)
and paper A.2 support these settings. Differences: our stratified 45k/5k training/
validation split (seed 42), validation-selected best checkpoint and MPS execution;
the [upstream loader](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/dataset/cifar100.py)
uses the official test partition as validation. Our reduced training portion also
changes the number of updates per epoch. Single-seed results cannot establish
stable improvements or be compared directly to paper accuracies. Shared loss code
removes the target logit exactly instead of the reference's finite -1000 mask.

All distillation candidates remain provisional. This branch includes Full DKD's
seed, split, device and output settings from
[PR #10](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/10);
the agreed seed-42 CE baselines are complete as recorded above.
DZH + Ke must confirm the common seed list, preprocessing/split,
schedule, warmup interpretation and model-selection rule. Teacher paths still await
the verified checkpoint handoff. Use identical student
initialization/shuffle seeds and the same complete CE teacher checkpoint/manifest/hash
for KD, TCKD, NCKD and Full DKD. No pilot teacher or test-set tuning. Logs/weights
stay local. Existing runs retain their original configs; do not relabel historical
β=8 runs as unit-weight Table 1 NCKD or bypass resume configuration checks.


## CIFAR-100 component results (seed 42)

Both students completed 240 epochs on the same v6e-1 TPU with the same frozen
ResNet-32x4 teacher and 45,000/5,000 split. Each objective uses CE plus one
unit-weight component, with T=4 and 20 epochs of linear distillation warmup.
Best checkpoints are selected on validation accuracy.

| Condition | Best epoch | Best validation accuracy | Epoch 240 accuracy | MPS reload accuracy |
| --- | ---: | ---: | ---: | ---: |
| TCKD-only | 161 | 67.74% | 67.14% | 67.74% |
| NCKD-only | 188 | 73.70% | 73.52% | 73.70% |

NCKD-only led TCKD-only by 5.96 percentage points in this single-seed validation
comparison. The CE baseline used MPS, so device differences limit direct
comparison to CE. The official test set was not evaluated.

The run used base commit `1f0200786c6fb720aba36782bcdd0801a78eabf8` plus the
BatchNorm buffer-update patch retained as `batchnorm.patch` in group storage
`/mnt/group/cifar100-bn-fixed-s42-ff753780`. Patch SHA-256
`a4eb18fffceee47cf3e815d34c1b270cbb8d5fe383e0f8a40ba4790475ea34d4`.
Training-code SHA-256 `dd81b6eb28f33333b194dd93d0c4d1f012d127e06b9f3e3812e98c25dbf73a30`.
That directory also holds the exact configs, original metrics and checkpoints.
Earlier TPU runs with stale BatchNorm statistics are excluded.

[Result CSV](../../results/cifar100_ablation_validation_s42_20261115.csv)
