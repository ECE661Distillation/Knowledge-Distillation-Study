# Before spending training compute

The checks below run ordinary PyTorch code. They do not provision cloud resources or call a large-model API. Paid API calls and GPU/TPU allocations still require the user's explicit confirmation of the resource and budget. Current work uses local CPU/MPS only.

Use the shared ece661-kd Conda environment described in [environment.md](environment.md), then run `python -m scripts.check_environment` before these commands. The Python 3.11.15 recheck passed the pinned environment check, all 72 tests, synthetic smoke and bounded real CIFAR-100 CE/KD/DKD MPS probes; see [actual evidence](compute_preflight_status.md). Earlier three-epoch learning-trend results retain their original Python 3.12.14 provenance.

## Numerical and checkpoint guards

Each training batch checks scalar loss before backward, and student gradient norm before optimizer.step. NaN/Inf or no student gradients stops the job immediately. Finite gradients are not clipped (the norm check uses an infinite clipping bound). Validation records raw CE and rejects non-finite loss. Best and last checkpoints use atomic replacement, so a failed write does not replace the previous complete file.

All methods use the same training/evaluation loop. Supervised CE remains in KD/DKD/component objectives. Loss fields and coefficients must be explicit; unused fields are rejected instead of silently ignored. The runner records raw components, warmup factor, LR, validation CE/accuracy, training seconds and epoch seconds (training, validation and checkpoint work).

## Bounded three-epoch local check

The dedicated student_development.yaml is provisional and marked development. It uses the same proposed stratified 45,000/5,000 split and seed 42, batch 64, MPS, CE, SGD lr 0.05 / momentum 0.9 / weight decay 0.0005. Its three-epoch constant LR matches the first three epochs of the reference schedule. It is not a final baseline and does not use the official test set.

From the repository root:

```sh
python -m scripts.run_cifar100 --config configs/cifar100/student_development.yaml --role student --stop-after-epoch 1
python -m scripts.run_cifar100 --config configs/cifar100/student_development.yaml --role student --resume outputs/<first-run-id>/last.pt
```

Development is capped at five complete epochs. Pilot mode remains capped at one epoch and may truncate batches; pilot resume is still rejected. A clean boundary stop retains the original configuration, optimizer/scheduler, RNG and shuffle state. Resume creates a new run directory and continues with the original epoch number, including warmup. Do not change source files/configs or replace teacher artifacts between the two commands.

The implementation fingerprint deliberately rejects resume after relevant source changes. Docs-only changes do not change that fingerprint. Evaluation checkpoints can still be loaded through the original CPU-safe helper. Cross-device/version exact replay is not guaranteed; validate continuation on the actual target backend before a long job.

## Teacher provenance and loss settings

CE teacher runs export teacher_manifest.json with checkpoint SHA-256, source config, best epoch and validation metrics, job completion, architecture and exact data split. Set teacher_checkpoint to the indicated best model and teacher_manifest to that manifest. A resumed teacher job may still refer to the earlier run's best file; preserve it and verify its hash.

The loader checks file/config agreement, ResNet-32x4/100 classes, finite state/metrics, full teacher training fraction and matching split seed/fraction/hash. A completed baseline teacher also needs complete shared-validation metrics. A teacher trained on all 50,000 images has seen our proposed validation images and cannot silently substitute for a 45,000-image teacher.

For brief wiring tests only, allow_unvalidated_teacher: true may be set with purpose pilot/development. Baseline mode refuses this override and rejects short/development sources. Such a teacher cannot support an accuracy conclusion. Completion/provenance checks do not establish scientific teacher quality; inspect its full training curve and validation performance before central comparisons.

Proposed reference templates (still require team agreement and source paths):

| Template | Total student objective | Distillation warmup |
| --- | --- | --- |
| kd_reference.yaml | 0.1 CE + 0.9 KD, T=4 | None |
| dkd_reference.yaml | CE + TCKD + 8 NCKD, T=4 | min(epoch/20, 1) |

These coefficient conventions follow [MDistiller's fixed config revision](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/engine/cfg.py) and [pair schedule](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/configs/cifar100/dkd/res32x4_res8x4.yaml). They are not an assertion that final team settings have been agreed. Do not compare total loss magnitudes across differently weighted objectives as though they were the same metric.

TCKD-only/NCKD-only use their named modes with the inactive coefficient explicitly zero, and retain positive CE. Teacher construction preserves student RNG; teacher inference is frozen/eval/no-grad. Validation now has a dedicated generator to avoid consuming training augmentation RNG. This is an explicit RNG-isolation change relative to the first scaffold, not a split change.

## Target GPU before a full run

On an already approved CUDA allocation, use cuda_smoke.yaml first. It requests cuda explicitly and fails before dataset work if CUDA/PyTorch is unavailable, preventing a silent CPU fallback. Start with one GPU: the runner is single-device, with no distributed or mixed-precision implementation.

```sh
python -m scripts.run_cifar100 --config configs/cifar100/cuda_smoke.yaml --role student
```

This is only 20 training batches and 3 validation batches. On that target, verify GPU name, finite values, checkpoint load, throughput and memory. Also check boundary stop/resume and the chosen distillation method before authorizing the full schedule. CUDA has not been validated by local MPS results. Estimate cost from that device's measured end-to-end runtime and the actual quoted rental price, not by scaling Mac timings.

Before a paid job, ensure outputs/checkpoints live on storage that survives the planned job interruption. Training process exit does not release a cloud VM; agree how the allocation will be stopped and how results will be copied before starting it. These scripts never manage cloud billing or terminate instances automatically.

## TPU and outstanding research work

The runner currently rejects TPU/XLA/meta devices. No TPU runtime was installed or allocated. Current [Google PyTorch TPU documentation](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) describes TorchTPU's native backend; this project still needs backend/operator, synchronization, RNG/checkpoint and actual hardware validation before claiming support. TPU is not required to establish these CIFAR baselines.

Full teacher training/quality validation, final shared settings, central multi-seed comparisons, final test-set evaluation and reduced-data experiments remain pending. Local short checks establish implementation behavior and learning direction, not a final reproduction claim.
