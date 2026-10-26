# CIFAR-100: first-week baselines and loss validation

DZH leads teacher/student baselines, classical KD, full DKD and teacher-checkpoint sharing. Ke leads component decomposition/ablations. Review shared src/config changes together. All training uses the shared loop, not a copy in this directory.

## Start with tests and a short pilot

From the repository root in the project virtual environment:

```sh
python -m pytest -q
python -m scripts.run_cifar100 --config configs/cifar100/baseline_pilot.yaml --role student --download
python -m scripts.run_cifar100 --config configs/cifar100/baseline_pilot.yaml --role teacher
```

The first download is approximately 161 MiB; omit `--download` once data exists. Each pilot trains 3 batches of 4 examples and evaluates 3 validation batches. The pilot's seed 42, 10% validation split and optimizer settings are provisional probes, not final research settings. Tiny-run accuracy is not a finding, and its checkpoint is not a validated teacher.

Outputs stay under ignored outputs/<run-id>: config.yaml, metadata.json (including split hash and Conv2d/Linear FLOP convention), split.json, environment.txt, metrics.jsonl, best.pt, last.pt and summary.json. Inspect device, runtime and process peak RSS before selecting a compute plan. MPS allocation is current allocation, not peak GPU memory. A three-batch timing includes startup and does not establish a reliable 240-epoch budget.

For a compute-only timing at the proposed batch size, with one warmup and three timed synthetic steps:

```sh
python -m scripts.profile_cifar100 --role student --batch-size 64 --output outputs/hardware-student.json
python -m scripts.profile_cifar100 --role teacher --batch-size 64 --output outputs/hardware-teacher.json
```

Choose fresh output names for another profile. These short timings exclude loading/evaluation/checkpointing and sustained thermal effects; they are initial compute estimates, not promised wall-clock training times.

## Real baselines after configuration review

Review configs/cifar100/baseline_reference.yaml with Ke: validation fraction, split seed, training seeds, augmentation, reference schedule, compute and any deviations. Fill null fields and set status: agreed as required by the existing experiment protocol. Use the same agreed file for both roles:

```sh
python -m scripts.run_cifar100 --config configs/cifar100/baseline_reference.yaml --role teacher
python -m scripts.run_cifar100 --config configs/cifar100/baseline_reference.yaml --role student
```

To resume an interrupted baseline, use the same role/config and add `--resume outputs/<previous-run-id>/last.pt`. Each epoch uses the full agreed training/validation portions. The official test set is never used by this runner. Shared checkpoints need split hash, architecture, config, seed, commit, validation metrics and SHA-256; use the team-approved storage location outside Git.

## Next phase

KD/DKD terms, component reporting, numerical checks and the optional frozen-teacher trainer interface are implemented. Configuration-driven KD/DKD/ablation training, warmup, final test evaluation and reduced-data experiments are not implemented yet. See [first-week scope and sources](../../docs/cifar100_week1.md) and [fair-comparison protocol](../../docs/experiment_protocol.md).
