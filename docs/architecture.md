# Architecture

Dependencies flow from experiments/scripts → shared src → PyTorch. YAML contains settings, not executable code. Keep one training loop in src/train.py; experiment folders should assemble components and analysis, not copy loops.

Implemented interfaces:
- `MLP(input_dim, hidden_dim, num_classes)`: floating input batch → raw `[batch, classes]` logits.
- `resnet32x4(num_classes=100)` / `resnet8x4(num_classes=100)`: CIFAR `[batch, 3, 32, 32]` → raw logits. Compatible state-dict names/shapes with MDistiller's x4 basic-block models; no intermediate-feature return.
- `train_epoch(model, loader, optimizer, loss_fn, device, *, teacher=None)`: existing supervised calls and return value are unchanged. With a teacher, the loss takes `(student_logits, teacher_logits, targets)`; teacher is frozen, run in eval/no-grad mode. Caller places both models on device.
- Training now rejects non-scalar/non-finite losses, absent student gradients and non-finite gradient norm before optimizer.step. Finite gradients are not clipped. Both best and epoch-state checkpoints use atomic file replacement.
- `evaluate(model, loader, device)`: inference with accuracy as fraction, example count and raw supervised cross_entropy. Non-finite validation losses raise an error. Caller places model on device.
- `load_config(path)`: safe YAML mapping load only; it does not validate an experiment schema. `scripts/run_cifar100.validate_config(config)` separately validates CIFAR-100 settings, supported methods, bounded development runs and team agreement for formal baselines. A cross-experiment research schema is not implemented.
- checkpoint helpers: model state plus config, CPU-safe load; smoke checkpoints are not resumable training checkpoints.
- `src/checkpoint.py`: separate epoch-boundary training state, including optimizer/scheduler, Python/Torch RNG, shuffle generator and available accelerator RNG. Resume checks config, role, split/code hashes and referenced teacher artifacts, plus existence and SHA-256 of the previous best model before restoring state. The CIFAR-100 runner rechecks that best model before each teacher manifest, including the final manifest. CPU replay is tested with zero data-loader workers; cross-device/accelerator bitwise equivalence is not promised.
- `cifar100_training_sets(root, validation_fraction, split_seed, download=False)`: training and deterministic validation subsets of the official training set plus index manifest. Test data is not opened. Download is opt-in.
- `kd_loss(student, teacher, temperature)`: T²-scaled teacher-to-student KL, batch mean, no CE. Teacher logits are detached.
- `dkd_components(student, teacher, targets, temperature, reduction="mean")`: independently normalized target-vs-rest and non-target terms; `reduction="none"` supports per-example decomposition checks. `dkd_loss(..., alpha=..., beta=..., temperature=...)` explicitly combines them. No implicit CE, coefficient defaults or warmup.
- `model_cost(model)`: single CIFAR input; counts Conv2d/Linear MACs and reports 2 FLOPs/MAC, excluding bias/BN/ReLU/pooling. Preserves training flags and removes hooks.
- `scripts/profile_cifar100.py`: bounded synthetic SGD timing at a selected batch size, after warmup; fresh JSON output with device and cost conventions. No dataset download or accuracy claims.
- `StudentObjective`: explicitly weighted CE/KD/TCKD/NCKD/DKD with epoch-based distillation warmup and detached, sample-weighted component reporting. Unused loss fields are rejected.
- `src/teacher.py`: verifies teacher file hashes, source configuration, architecture, data access, split and validation metadata. A teacher constructor preserves the student's CPU RNG. Brief/development teachers require explicit non-research permission in config and cannot enter formal baseline runs.
- `scripts/run_cifar100.py`: shared CE/distillation assembly. Saves config, split, dependencies, code fingerprints, timings, memory, raw components, validation loss, best model and resumable state. Teacher CE jobs export teacher_manifest.json. Pilot is bounded to one epoch; development to at most five full epochs. --stop-after-epoch stops at an epoch boundary without changing the config. Resume rejects changed implementation files or teacher artifacts.

Current configuration/status, loss definitions, target-device checks and teacher handoff are maintained once in the [CIFAR-100 guide](cifar100_week1.md). Final test-set evaluation and reduced-data pipelines remain future work.
