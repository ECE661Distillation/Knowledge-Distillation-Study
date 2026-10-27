# CIFAR-100: first-week baselines and loss validation

DZH leads teacher/student baselines, classical KD, full DKD and teacher-checkpoint sharing. Ke leads component decomposition/ablations. Review shared src/config changes together. All training uses the shared loop, not a copy in this directory.

Current week-one decisions and role-by-role handoff: [shared plan](../../docs/cifar100_week1_plan.md). Zhonghan has relayed Ke's confirmation of the first-seed CE protocol and current implementation; baseline_candidate.yaml is now agreed. This is not a GitHub PR approval or merge authorization. Teacher package requirements are in [checkpoint handoff](../../docs/checkpoint_handoff.md).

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

The first-seed CE configuration in configs/cifar100/baseline_candidate.yaml was confirmed on 2026-10-27, as relayed by Zhonghan. It uses seed/split seed 42, a 45,000/5,000 split, batch 64 and the proposed 240-epoch SGD schedule on local MPS. baseline_reference.yaml remains an unfilled reference template. Use the same agreed file for both roles; do not launch a duplicate if the background job in the weekly plan is active:

```sh
python -m scripts.run_cifar100 --config configs/cifar100/baseline_candidate.yaml --role teacher
python -m scripts.run_cifar100 --config configs/cifar100/baseline_candidate.yaml --role student
```

To resume an interrupted baseline, use the same role/config and add `--resume outputs/<previous-run-id>/last.pt`. Each epoch uses the full agreed training/validation portions. The official test set is never used by this runner. Shared checkpoints need split hash, architecture, config, seed, commit, validation metrics and SHA-256; use the team-approved storage location outside Git.

## Distillation and next phase

The same runner now supports CE, KD, full DKD and component ablations with explicit warmup and raw component logging. Teacher CE jobs write teacher_manifest.json; configure both teacher_checkpoint and teacher_manifest for student distillation. Formal student runs reject pilot/development teachers. The KD/DKD reference YAMLs are provisional until seed, split and teacher paths are agreed and filled.

See [compute preflight](../../docs/compute_preflight.md) for the bounded three-epoch local check, epoch-boundary stop/resume and target-CUDA smoke configuration. Final test evaluation, reduced-data experiments and a full trained teacher still remain. Ke should review shared mathematical/interfaces changes before merging.
