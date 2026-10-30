# Architecture and shared interfaces

Experiments assemble datasets/models/configs; shared `src/` performs batch training, evaluation, loss and checkpoint work. Keep dataset-specific choices explicit instead of duplicating the training loop.

| Experiment | Entry point | Model/data |
| --- | --- | --- |
| MNIST | `python -m experiments.mnist.run` | `src/models/mlp.py`, `src/data/mnist.py`; CPU-only preliminary/debug workflow |
| CIFAR-10 reverse KD | `python -m scripts.run_cifar10` | `src/models/cifar_resnet.py`: ResNet20/56; `src/data/cifar10.py` |
| CIFAR-100 KD/DKD | `python -m scripts.run_cifar100` | `src/models/resnet.py`: ResNet32x4/8x4; `src/data/cifar100.py` |

The CIFAR-10 entry selects `dataset_name="cifar10"` in shared CIFAR orchestration. The existing CIFAR-100 entry/default signatures remain compatible. MNIST has separate bounded experiment assembly but calls the same batch trainer, evaluator and KD implementation.

## Contracts

- Models return raw `[batch, classes]` logits. Standard-width CIFAR ResNet20/56 and x4 models are different architectures/checkpoint formats. MNIST includes the original small smoke MLP plus its explicit student/teacher classes.
- Data loaders yield `(inputs, targets)`. CIFAR datasets return train/validation subsets plus a manifest; shared `src/data/splits.py` preserves the previous CIFAR-100 algorithm/hash. MNIST retains its existing split algorithm/manifest and returns an unevaluated test dataset. Official test data is not used for selection.
- `train_epoch(model, loader, optimizer, loss_fn, device="cpu", *, teacher=None)` returns mean loss. Caller places models on device. Supervised loss takes `(logits, targets)`; distillation takes `(student_logits, teacher_logits, targets)`. Teacher is frozen/eval/no-grad. Invalid scalar loss/gradients stop before the optimizer update.
- `evaluate(model, loader, device)` returns `accuracy` (0–1), `examples`, `cross_entropy`; invalid validation CE raises. `StudentObjective` supplies explicit CE/KD/TCKD/NCKD/DKD callbacks, warmup and raw component reports. Call `begin_epoch` each epoch. KD includes T² once, teacher-to-student KL and batch-mean reduction; CE is separate.
- `load_config(path)` only loads a safe YAML mapping. Experiment validators reject unsupported or unknown fields. CIFAR accepts CE/KD for CIFAR-10 and all implemented components for CIFAR-100; provisional research configurations cannot launch. MNIST accepts debug/preliminary CPU pilots only. Different dataset schemas and epoch limits are deliberate; do not interchange configs.
- `read_teacher_spec(config, *, dataset="cifar100", architecture="resnet32x4", num_classes=100)` validates source/hash/data access. `load_teacher(..., model_factory=None)` keeps old defaults and accepts the explicit CIFAR-10 factory. CIFAR-10 preprocessing must match; official teachers require complete training/validation. MNIST currently uses its own staged baseline metadata/checkpoint loader; do not feed those files into the CIFAR teacher loader.
- `save_checkpoint`/`load_checkpoint` save model+config only. `src/checkpoint.py` additionally saves optimizer/scheduler, epoch metadata, Python/Torch RNG and loader generator; CIFAR resume verifies config, role, split/source/teacher identity and the referenced best model. MNIST checkpoints do not support full training resume. CPU replay is checked with zero workers; accelerator/cross-version bitwise equality is not promised.
- Source fingerprints include shared dependencies. Implementation changes can invalidate old resumes; preserve old artifacts and use their matching source instead of disabling guards.
- `model_cost` counts Conv2d/Linear MACs for one `[1,3,32,32]` input, reports 2 FLOPs/MAC and excludes bias/BN/ReLU/pooling. `scripts/profile_cifar100.py` times bounded synthetic batches only; not sustained training speed.

## Where to look next

Dataset-specific instructions belong in [reverse KD](../experiments/reverse_kd/README.md), [MNIST](../experiments/mnist/README.md), and the [CIFAR-100 guide](cifar100_week1.md). Shared fairness rules are in [experiment protocol](experiment_protocol.md). Interim plans, raw logs and validation reports stay under ignored outputs/. Final test-set evaluation and reduced-data experiments are still pending.
