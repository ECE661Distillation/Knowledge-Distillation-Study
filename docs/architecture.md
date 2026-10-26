# Architecture

Dependencies flow from experiments/scripts → shared src → PyTorch. YAML contains settings, not executable code. Keep one training loop in src/train.py; experiment folders should assemble components and analysis, not copy loops.

Implemented interfaces:
- `MLP(input_dim, hidden_dim, num_classes)`: floating input batch → raw `[batch, classes]` logits.
- `train_epoch(model, loader, optimizer, loss_fn, device)`: loader yields `(inputs, class_indices)`; scalar differentiable loss; returns mean loss. Caller places model on device.
- `evaluate(model, loader, device)`: inference with accuracy as fraction and example count. Caller places model on device.
- `load_config(path)`: safe YAML mapping load only; research schema validation is not implemented.
- checkpoint helpers: model state plus config, CPU-safe load; smoke checkpoints are not resumable training checkpoints.

Next interfaces to agree: dataset factory returning train/validation/test loaders with persisted index manifests; model factory for CIFAR-specific ResNets (do not substitute ImageNet variants); distillation loss `(student_logits, teacher_logits, targets) → scalar` plus component reporting. Extend the shared trainer with an explicit optional frozen teacher and loss adapter; run teacher in eval/no-grad mode. The current supervised trainer does not yet support a teacher.

Implement KD/DKD in src/losses with reference-based tests. Agree KL direction, reduction, temperature squared scaling, CE weighting, masks and DKD coefficients before coding. Store source citation with implementation. Future resume checkpoints need optimizer/scheduler state, epoch and RNG state. Add these explicitly when real training starts.
