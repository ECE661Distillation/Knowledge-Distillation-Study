# Yanpei — MNIST Week 1

## Results

Full-data seed-42 runs completed on 2026-10-27. Metrics are the best accuracy
on the fixed 6,000-example validation set; the official test set was not
evaluated.

| Method | Validation accuracy | Best epoch | Parameters |
|---|---:|---:|---:|
| Student supervised | 98.2333% | 8 | 328,810 |
| Teacher supervised | 98.4333% | 9 | 2,395,210 |
| Classical KD Pilot | 98.2500% | 10 | 328,810 |

KD adds one correct validation example (+0.0167 percentage points).
One seed does not establish a stable benefit. No parameter search was run.

Small repository summaries: [CSV](../../results/mnist_week1_s42.csv) and
[provenance/model manifest](../../results/mnist_week1_s42_manifest.json).
CSV accuracy is a fraction; FLOPs count only linear forward work at two
FLOPs per MAC, excluding bias, activations, dropout and training.

## Fixed setup

`configs/mnist/week1.yaml` contains the run settings:
54,000 training / 6,000 validation samples; stratified split seed 42;
ToTensor [0,1], no augmentation; Adam lr 0.001, weight decay 0,
batch size 128, 10 epochs, no scheduler; training/shuffle seed 42;
local CPU with two threads.

Student is 784→300→300→10 with ReLU, no dropout.
Teacher is 784→1200→1200→10 with ReLU and dropout 0.5 after each hidden
activation. Outputs are raw logits; the original smoke MLP is preserved.

KD uses T=4 and lambda=0.5:
`(1-lambda) * CE + lambda * T**2 * KL(teacher || student)`.
KL uses student log-probabilities, detached teacher probabilities and
batchmean; T squared is applied once. The best Teacher Baseline is frozen
in eval/no-grad and excluded from the optimizer. Baseline and KD students
use identical fresh weights and shuffle seeds.
References: [Hinton et al., section 2](https://arxiv.org/abs/1503.02531),
[PyTorch KL interface](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.kl_div.html).

## Reproduction and safeguards

Use the existing pinned `ece661-kd` environment from the repository root.
Yanpei's actual experiment runs must be on `yanpei-dev`; the runner checks
the branch. These commands document the workflow, not an automatic rerun.

```sh
python -m pytest -q -p no:cacheprovider
python -m experiments.mnist.run --config configs/mnist/debug.yaml
python -m experiments.mnist.run --config configs/mnist/week1.yaml --methods student teacher
python -m experiments.mnist.run --config configs/mnist/week1.yaml --methods kd --teacher-run "outputs/BASELINE_RUN_ID"
```

Replace BASELINE_RUN_ID with the new directory printed by the baseline
stage. Fresh checkouts need a separately approved MNIST download and split
creation via `src.data.mnist.load_mnist_datasets(download=True, ...)`.
Match the fixed data settings above and verify the split fingerprint in
the manifest. Downloads are disabled in the runner; the original shared
`configs/mnist/example.yaml` stays unchanged.

Debug configuration is limited to 1,024 examples, two epochs and 120 seconds
per method. Approved Week 1 runs use the full split, at most ten epochs and
30 minutes per method. Shared train/evaluate/checkpoint interfaces are
unchanged; MNIST-local adapters reuse the existing training loop.

39 code tests pass, covering data, models, KD math, checkpoint reuse and
branch guards. All three full runs completed ten epochs and their best
checkpoints reproduced the recorded validation accuracy after reload.

## Artifacts and limits

Full report and curves: `outputs/mnist-week1-report-s42-20261027/`.
Original baseline and KD run directories, exact split/source fingerprints,
model paths and checksums are recorded in the small manifest.
Data, full indices, run logs, source snapshots and model weights stay
ignored by Git. Private model sharing has not been configured.

Runs used base HEAD 516da35 plus uncommitted source; that historical HEAD
alone does not reproduce them. Use the recorded source/config fingerprints
or saved snapshots. Checkpoints contain weights and config, without
optimizer/RNG resume. Separate KD expects local baseline metadata; moving
the original archives across machines requires resolving their local paths.

Review shared-src/config changes with affected owners before merge.
Further seeds, temperature or Missing-class experiments are separate work.
No course key, SSH, TPU, paid API or cloud budget was used.
