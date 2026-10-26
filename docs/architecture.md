# Architecture

Dependencies flow from experiments/scripts → shared src → PyTorch. YAML contains settings, not executable code. Keep one training loop in src/train.py; experiment folders should assemble components and analysis, not copy loops.

Implemented interfaces:
- `MLP(input_dim, hidden_dim, num_classes)`: floating input batch → raw `[batch, classes]` logits.
- `resnet32x4(num_classes=100)` / `resnet8x4(num_classes=100)`: CIFAR `[batch, 3, 32, 32]` → raw logits. Compatible state-dict names/shapes with MDistiller's x4 basic-block models; no intermediate-feature return.
- `train_epoch(model, loader, optimizer, loss_fn, device, *, teacher=None)`: existing supervised calls and return value are unchanged. With a teacher, the loss takes `(student_logits, teacher_logits, targets)`; teacher is frozen, run in eval/no-grad mode. Caller places both models on device.
- `evaluate(model, loader, device)`: inference with accuracy as fraction and example count. Caller places model on device.
- `load_config(path)`: safe YAML mapping load only; research schema validation is not implemented.
- checkpoint helpers: model state plus config, CPU-safe load; smoke checkpoints are not resumable training checkpoints.
- `src/checkpoint.py`: separate epoch-boundary training state, including optimizer/scheduler, Python/Torch RNG, shuffle generator and available accelerator RNG. Resume checks config, role and split hash. CPU replay is tested with zero data-loader workers; cross-device/accelerator bitwise equivalence is not promised.
- `cifar100_training_sets(root, validation_fraction, split_seed, download=False)`: training and deterministic validation subsets of the official training set plus index manifest. Test data is not opened. Download is opt-in.
- `kd_loss(student, teacher, temperature)`: T²-scaled teacher-to-student KL, batch mean, no CE. Teacher logits are detached.
- `dkd_components(student, teacher, targets, temperature, reduction="mean")`: independently normalized target-vs-rest and non-target terms; `reduction="none"` supports per-example decomposition checks. `dkd_loss(..., alpha=..., beta=..., temperature=...)` explicitly combines them. No implicit CE, coefficient defaults or warmup.
- `model_cost(model)`: single CIFAR input; counts Conv2d/Linear MACs and reports 2 FLOPs/MAC, excluding bias/BN/ReLU/pooling. Preserves training flags and removes hooks.
- `scripts/profile_cifar100.py`: bounded synthetic SGD timing at a selected batch size, after warmup; fresh JSON output with device and cost conventions. No dataset download or accuracy claims.
- `scripts/run_cifar100.py`: CE baseline assembly only, using the shared trainer/evaluator. Saves config, split, dependency versions, code commit/dirty status, timings, memory, metrics, best model and resumable last state. Pilot mode is bounded and labeled separately.

Next: agree the CIFAR-100 real-run settings and validated teacher manifest with Ke; add explicit CE/KD/DKD coefficients and warmup in a distillation runner; then connect Ke's component ablations to the same pipeline. Final test-set evaluation and reduced-data subset manifests are still future work. Keep MNIST and CIFAR-10 work in their owners' branches. See [first-week mathematical conventions and references](cifar100_week1.md).
