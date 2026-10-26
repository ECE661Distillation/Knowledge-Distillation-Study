# Experiment protocol

Before real runs, agree all null research config values. Example seeds and model names are provisional. Version split and subset index manifests with checksums. Create validation only from training data, keep it fixed within each dataset, and reserve official test sets for final evaluation. Select settings on validation, never on test.

Within comparisons match student architecture, optimizer, scheduler, batch size, epochs, augmentation, seed set and evaluation procedure; vary only declared factors. Use several agreed seeds and report per-seed outcomes plus mean and standard deviation. Do not invent results.

MNIST: supervised vs KD, temperatures 1/4/8/20, and missing-class transfer data. Specify which class is omitted, whether CE sees it, and evaluate all test classes plus per-class results. CIFAR-10: ResNet-20 teacher → ResNet-56 student vs supervised ResNet-56. CIFAR-100: ResNet-32x4 → ResNet-8x4; CE, KD, TCKD-only, NCKD-only and full DKD with explicitly defined coefficients.

For reduced data, select 50% from the fixed training portion after validation separation; share exact subset indices across methods. Teacher retains 100% of that training portion, never validation/test access for fitting. Record separate teacher and student data manifests.

Use run IDs such as `cifar100-dkd-s42-YYYYMMDDTHHMMSS`. Under outputs/<run-id>/ save resolved config, split/subset checksums, seed, git commit and dirty status, dependency versions, device, logs, checkpoint origin/checksum and metrics. Record accuracy, parameter counts and FLOPs with tool/input-shape conventions, plus training curves. No real run logger is implemented yet.

Keep datasets in data/, checkpoints in checkpoints/, logs/config snapshots in outputs/. These directories are ignored. Small reviewed CSV summaries belong in results/ using results/schema.csv. Never delete other runs.

Share teacher checkpoints using a team-approved private Drive folder or equivalent outside Git. Record file URL/access instructions, SHA-256, architecture, dataset/split manifest, training config, seed, commit and validation metrics in the PR or a small manifest. Verify hash and model compatibility before reuse. No checkpoint has been uploaded by setup.
