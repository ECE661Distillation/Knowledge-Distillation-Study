# Experiment protocol

Before formal runs, jointly confirm all research settings. A provisional template or pilot value is not agreement. Use a committed, clean implementation and preserve each run's exact configuration.

## Fair comparisons

- Create fixed validation splits only from training data; share index manifests/checksums. Official test sets are reserved for final evaluation, never hyperparameter selection.
- Match student architecture, optimizer, schedule, batch size, epochs, augmentation, seed set and evaluation within controlled comparisons; vary only declared factors.
- Target three agreed seeds for central CIFAR-100 CE/KD/DKD comparisons; report each outcome, mean and standard deviation. Keep pilots separate from research results.
- Record accuracy, parameters, inference FLOPs with tool/input conventions, and training curves. Explain deviations from references and optimization-step differences.

## Study-specific controls

- MNIST: supervised/KD, T=1/4/8/20, missing-class transfer data. Specify omitted class and CE access; evaluate all classes and per-class/confusion results.
- CIFAR-10: ResNet-20 teacher → ResNet-56 student versus supervised ResNet-56.
- CIFAR-100: ResNet-32x4 → ResNet-8x4; CE, KD, TCKD-only, NCKD-only and full DKD. Shared objectives, configs, teacher and resume rules are in the [CIFAR-100 guide](cifar100_week1.md).
- Reduced data: select 50% from the fixed training portion after validation separation, using identical subsets across methods. Teacher retains 100% of that training portion and no validation/test fitting access. Record both access manifests.

## Records and sharing

Use unique run IDs. Save resolved config, split/subset hashes, seed, commit/dirty state, dependency/device versions, logs, checkpoint origins/hashes and metrics under outputs/<run-id>/. Keep datasets, checkpoints and raw outputs out of Git; only small reviewed summaries belong in results/ (CSV schema: results/schema.csv). Never delete other runs or a checkpoint still referenced by a resumed run.

Share validated teacher checkpoints through team-approved private storage, with upload permission and provenance; verify hashes and quality before reuse. File compatibility is not a quality check. No runtime, API budget, dataset access or agreed protocol may change silently.
