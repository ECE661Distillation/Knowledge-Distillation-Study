# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [CIFAR-100 guide](../../docs/cifar100.md) for config status, loss definitions, entry points, teacher handoff and evidence. Current work is code/config review only; training remains stopped.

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

All candidates remain provisional. DZH has filled Full DKD's seed, split, device
and output settings in [PR #10](https://github.com/ECE661Distillation/Knowledge-Distillation-Study/pull/10),
which is still open as of 2026-11-07; those updates are not yet in main or this branch.
After integration, DZH + Ke must confirm the common seed list, preprocessing/split,
schedule, warmup interpretation and model-selection rule. Teacher paths still await
the verified checkpoint handoff. Use identical student
initialization/shuffle seeds and the same complete CE teacher checkpoint/manifest/hash
for KD, TCKD, NCKD and Full DKD. No pilot teacher or test-set tuning. Logs/weights
stay local. Existing runs retain their original configs; do not relabel historical
β=8 runs as unit-weight Table 1 NCKD or bypass resume configuration checks.
