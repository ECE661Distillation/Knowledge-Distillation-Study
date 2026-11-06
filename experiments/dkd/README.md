# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [CIFAR-100 guide](../../docs/cifar100.md) for config status, loss definitions, entry points, teacher handoff and evidence. Current work is code/config review only; training remains stopped.

## Ke: component-ablation proposals

`configs/cifar100/tckd_candidate.yaml` and `nckd_candidate.yaml` copy the
data/model/training protocol from `baseline_candidate.yaml`. Both retain
`status: provisional`; training needs Ke + DZH agreement and a verified teacher.

| Condition | Total objective |
| --- | --- |
| TCKD-only | CE + warmup × 1 × TCKD |
| NCKD-only | CE + warmup × 8 × NCKD |
| Full DKD reference | CE + warmup × (1 × TCKD + 8 × NCKD) |

These are deletion ablations: the active coefficient is unchanged from
`dkd_reference.yaml`. Proposed T=4 and warmup=min(epoch/20, 1) are shared.
Every component already includes T² and a batch mean; do not multiply T² again.
NCKD is the conditional distribution over the 99 non-target classes. Both
conditions retain supervised CE. Classical KD weights NCKD by the teacher's
non-target probability per example; it is not generally TCKD + NCKD.

The conventions were checked against the authors' [DKD implementation](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py).
Our shared implementation removes target logits exactly instead of using the
reference's finite -1000 mask. Independent 100-class probability-based tests
check loss values and student gradients at epochs 1/10/20; teacher logits are detached.

Before running, DZH and Ke must align the final CE/KD/DKD and ablation configs:
identical split, preprocessing, student initialization seed, training schedule,
model-selection rule and teacher checkpoint/hash. The current proposed seed is
42 and split is 90/10, not an approved multi-seed protocol. Do not substitute a
pilot teacher. DZH provides the complete teacher manifest and checkpoint;
Ke fills both ablation paths and verifies the shared provenance checks.
