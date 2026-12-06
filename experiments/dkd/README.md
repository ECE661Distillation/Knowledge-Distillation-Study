# CIFAR-100 component analysis and DKD

The completed study uses ResNet-32×4 → ResNet-8×4, a fixed 45,000/5,000 train/validation split, and student seed 42. All five student conditions use TPU training for 240 epochs. The teacher was trained on MPS and reaches 78.52% validation accuracy.

| Student objective | Best validation accuracy |
| --- | ---: |
| CE | 72.12% |
| CE + classical KD | 73.80% |
| CE + 1×TCKD | 67.74% |
| CE + 1×NCKD | 73.70% |
| CE + TCKD + 8×NCKD | 75.40% |

All distillation terms use T=4 and 20-epoch linear warmup; CE is never warmed up. Classical KD retains its per-example coupling: KD = TCKD + (1 − teacher target probability) × NCKD. T² and minibatch averaging are each applied once. Unit component weights follow Zhao et al. Table 1; Full DKD is a separate objective, not a unit-weight deletion ablation.

Completed unit-weight settings are `configs/artifact/cifar100_student_tckd_s42.yaml` and `cifar100_student_nckd_s42.yaml`. The CE/KD/Full DKD configs and teacher-handoff commands are linked in the [root README](../../README.md). Provisional candidate/reference files are retained for historical context; they are not the final-run entry points.

The ablations used base commit `1f0200786c6fb720aba36782bcdd0801a78eabf8` plus `batchnorm.patch`, SHA-256 `a4eb18fffceee47cf3e815d34c1b270cbb8d5fe383e0f8a40ba4790475ea34d4`. Training-code SHA-256: `dd81b6eb28f33333b194dd93d0c4d1f012d127e06b9f3e3812e98c25dbf73a30`. The patch, exact configs, original metrics, and checkpoints remain in group storage `/mnt/group/cifar100-bn-fixed-s42-ff753780`. The merged implementation provides the separately validated BatchNorm repair for new runs. Both component best checkpoints reproduced their TPU accuracy under MPS evaluation. Earlier runs with stale BatchNorm statistics are excluded.

See [results and provenance](../../results/README.md), [training guide](../../docs/cifar100.md), and the [report](../../report/report.pdf). The official test set was not evaluated.
