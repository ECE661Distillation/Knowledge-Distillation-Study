# Result inventory

Accuracy columns in the original validation CSVs are fractions (0–1). Report tables express them as percentages. FLOPs count Conv2d/Linear operations only, with 1 MAC = 2 FLOPs.

| Evidence | Files |
| --- | --- |
| MNIST three-student-seed temperature/missing-digit comparison | `mnist_temperature_and_missing_class.pdf`, `mnist_study_summary.csv` |
| Historical MNIST pilot | `mnist_pilot_s42_20261027.csv`, companion manifest |
| CIFAR-10 paired seeds 42 and 43 | `cifar10_reverse_kd_validation_s42.csv`, `cifar10_reverse_kd_validation_s43.csv` |
| CIFAR-100 MPS teacher and historical student CE | `cifar100_ce_validation_s42_20261107.csv` |
| CIFAR-100 TPU unit-weight ablations | `cifar100_ablation_validation_s42_20261115.csv` |
| CIFAR-100 TPU KD and Full DKD | `cifar100_kd_dkd_validation_s42_20261116.csv` |
| CIFAR-100 TPU student CE | `cifar100_student_ce_validation_s42_20261118.csv` |
| CIFAR-100 learning curves | `cifar100_student_curves_s42_20261116.csv`, companion PNG, `cifar100_student_ce_curve_s42_20261118.csv` |

The MNIST summary CSV transcribes rounded means/sample standard deviations from the reviewed PDF. Its unit is percent, as named in the columns; it is not an export of raw per-example predictions or full-precision metrics. Seeds 42–44 use one fixed teacher and split. Full per-seed raw MNIST tables are not distributed in this artifact.

The historical CIFAR-100 MPS student CE (71.50%) is distinct from the TPU student CE (72.12%); the report uses the latter in the five-way student comparison. Classical KD uses CE+KD; the two component conditions use CE+1×TCKD or CE+1×NCKD; Full DKD uses CE+TCKD+8×NCKD. All four distillation conditions use T=4 and 20-epoch warmup.

Original CSV run IDs, code revisions, checkpoint hashes, and config paths are retained for traceability. An original config path can refer to private local/group storage; portable copies of completed CIFAR-10 and ablation settings are in `configs/artifact/`, with only machine-specific paths relocated. The ablations ran on base `1f02007` plus the archived BatchNorm patch (SHA-256 `a4eb18fffceee47cf3e815d34c1b270cbb8d5fe383e0f8a40ba4790475ea34d4`); the source repair in merged main supports new runs but is a different implementation snapshot. See the existing [ablation record](../experiments/dkd/README.md) for source fingerprints.

All reported results are validation-selected; no official test-set evaluation or reduced-data extension is claimed. Weights, original datasets, full logs, and private course-compute credentials are excluded. Original checkpoints and records remain in their existing storage.
