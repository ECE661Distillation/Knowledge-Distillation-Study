# DZH first-week status - October 25, 2026 (America/New_York)

Historical snapshot: permissions, environment and implementation have since progressed. See the [current week-one plan](cifar100_week1_plan.md) and [later validation evidence](compute_preflight_status.md). The original observations below are retained unchanged.

Implementation, numerical checks and bounded real-data pilots are complete locally. **The entire first week is not complete:** final configuration agreement, full baseline training and teammate review still remain. GitHub currently blocks delivery because the connected account has read-only repository access.

## Evidence

- Branch: `feat/cifar100-week1`, based on main `80f9a911bd64640899ae82cb15626a02cdffbb1e`.
- Core implementation: `a9e4773`; hardware tool and the exact source used for real-data pilots: `d2391a8`.
- Existing plus new CPU tests: **28 passed** (`python -m pytest -q`). Original synthetic smoke also passed.
- Both models strictly loaded their weights into the pinned official MDistiller models and produced exactly equal logits. KD/DKD loss and gradient parity passed; mathematical details and sources are in [cifar100_week1.md](cifar100_week1.md).
- MPS KD/DKD loss and gradient comparison against CPU passed in float32 (rtol 1e-4, atol 1e-5). Maximum gradient difference: 4.85e-8.
- Two initial real-data pilots: each role trained 12 examples and evaluated 12 validation examples. Two runtime pilots: each role trained 1,280 examples and evaluated 192 validation examples. All used MPS, a shared split and clean committed source.
- All four pilot best checkpoints loaded successfully on CPU with finite outputs; their saved epoch state matched. Checkpoints are diagnostic artifacts, **not validated teachers**.
- Datasets, checkpoints, local outputs and the environment were confirmed ignored by Git. No checkpoint was uploaded. No GitHub rule or CI setting was changed; no branch was merged.

Inspectable numeric summary, configurations, run IDs and checkpoint hashes: [results/cifar100_week1_checks.json](../results/cifar100_week1_checks.json). It intentionally contains no research-accuracy comparison. Full configs, dependency snapshots, logs and weights remain in the ignored local outputs/<run-id> folders.

## Local hardware and initial budget

Actual device: **Apple M2, 8 GiB RAM, MPS**; macOS 15.2, Python 3.12.14, torch 2.14.1. The repository recommends Python 3.11; it was unavailable locally, so testing used an isolated 3.12 environment. CUDA was not tested. The initial restricted environment reported MPS unavailable; these actual MPS runs were performed with hardware access enabled.

| Network | Parameters | Conv/Linear FLOPs per image | Synthetic median step, batch 64 | Real training step, batch 64 |
| --- | ---: | ---: | ---: | ---: |
| Teacher ResNet-32x4 | 7,433,860 | 2,166,081,536 | 0.2683 s | 0.3266 s |
| Student ResNet-8x4 | 1,233,540 | 354,142,208 | 0.0639 s | 0.0830 s |

FLOPs use 2 FLOPs/MAC and exclude bias, BatchNorm, ReLU and pooling. Synthetic timings use 1 warmup + 3 measured SGD steps. Real timings use 20 batches and include training-data loading/augmentation, forward, backward and optimizer work. The runtime probe uses the proposed SGD settings (lr 0.05, momentum 0.9, weight decay 0.0005) for measurement only. Its exact provisional configuration is preserved in the numeric summary.

At the proposed 45,000-example training portion, batch 64 gives 704 steps/epoch. Multiplying these short real-data timings by 704 and 240 gives roughly **15.3 hours for one teacher baseline and 3.9 hours for one student baseline**. These are initial projections, not promised wall-clock durations: they exclude validation/checkpoint time and do not measure sustained thermal throttling. Multiple seeds and distillation runs add substantial compute. No long-running job is active.

Runtime-pilot process peak RSS was approximately 665 MiB for the student and 664 MiB for the teacher. This is process RSS, not peak GPU or total system memory. MPS figures in raw profiles are current allocation after the step, not peak allocation.

## Split and next actions

The pilot proposes a class-stratified 90%/10% split from the official training set: 450 examples/class for training, 50/class for validation, split seed 42. Hash:

`f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78`

The hash is a pilot record, not team agreement. The test set was not opened. The official archive was verified against MD5 `eb9058c3a382ffc7106e4002c42a8d85`.

1. Restore push access: GitHub account `longsail313` has READ permission; the feature-branch dry run failed with HTTP 403, “Write access to repository not granted.” A repository admin needs to grant Write access. Then push this branch and open a PR for Ke to review; never merge main automatically.
2. Agree the validation split, seed list, training schedule and compute with Ke, as required by [experiment_protocol.md](experiment_protocol.md). The original example config is preserved; the new full-run reference config still has null fields and provisional status.
3. Train and validate the full teacher/student baselines using the shared runner. Preserve split/config/checkpoint provenance and agree a teacher-sharing location outside Git.
4. Next scheduled phase: connect KD/DKD coefficients and explicit warmup to the shared runner; Ke's TCKD/NCKD ablations must reuse the same pipeline and teacher. Reduced-data work remains optional and later.

## File-by-file change inventory

| File | Change |
| --- | --- |
| README.md | Actual implementation status, environment note and first-week entry point |
| configs/cifar100/baseline_pilot.yaml | Explicitly provisional, bounded path/hardware probe |
| configs/cifar100/baseline_reference.yaml | Reference schedule with unresolved split/seed fields |
| docs/architecture.md | Models, losses, teacher callback, data, profiling and resume contracts |
| docs/experiment_protocol.md | Pilot/final distinction, saved manifests and checkpoint origins |
| docs/cifar100_week1.md | Mathematical definitions, pinned references and validation scope |
| docs/cifar100_week1_status.md | Actual checks, timings, limits and remaining work |
| experiments/dkd/README.md | DZH/Ke boundary and runnable pilot/baseline/profile commands |
| scripts/run_cifar100.py | Shared-loop CE baseline assembly, logging and guarded resume |
| scripts/profile_cifar100.py | Bounded synthetic hardware timing with fresh output paths |
| src/checkpoint.py | Epoch state with optimizer, scheduler, RNG and split/config guards |
| src/data/__init__.py | Importable shared data package |
| src/data/cifar100.py | Deterministic class-stratified manifests and separate validation transforms |
| src/losses/__init__.py | Public KD/DKD term exports |
| src/losses/kd.py | Explicit temperature-scaled teacher-to-student KL |
| src/losses/dkd.py | Stable TCKD/NCKD terms and explicitly weighted DKD |
| src/models/__init__.py | Export CIFAR x4 factories, retaining MLP |
| src/models/resnet.py | Reference-compatible x4 CIFAR teacher/student models |
| src/profiling.py | Documented Conv2d/Linear MAC/FLOP convention |
| src/train.py | Additive frozen-teacher callback; preserve supervised API |
| tests/test_cifar100.py | Architecture, split, provenance, cost and resume checks |
| tests/test_distillation.py | Independent loss/gradient, decomposition and teacher-freeze checks |
| third_party/mdistiller.LICENSE | Retain reference attribution and upstream license |
| results/cifar100_week1_checks.json | Small diagnostic summary; no research accuracy claims |

MNIST and CIFAR-10 experiment/config files, teammate results, synced PDFs and repository protections were not modified.
