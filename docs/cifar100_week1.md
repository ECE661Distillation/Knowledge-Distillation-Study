# CIFAR-100 first week: scope, definitions and validation

This records the initial October 25 implementation scope. The shared loss definitions and references below still apply; later runner/guard/development features are documented in [compute_preflight.md](compute_preflight.md).

Team proposal pp. 3-4 assigns Oct. 27-Nov. 2 to splits/configurations, hardware profiling, baselines and KD/DKD loss validation. DZH owns ResNet-32x4 teacher and ResNet-8x4 student baselines, classical KD and full DKD; Ke owns component ablations. Required experiments take priority over reduced-data extensions.

## Implemented and intentionally pending

- Implemented: CIFAR x4 models; class-stratified training/validation manifests; opt-in dataset download; CE baseline/pilot runner; SGD/MultiStepLR; per-epoch metrics and provenance; best weights and epoch-boundary resume; numerical KD/DKD terms and component reporting; optional frozen-teacher training interface; Conv2d/Linear cost counting.
- Pending: agreed final split/seed list/schedule/compute budget; fully trained, validated baseline checkpoints; teacher storage location; configuration-driven distillation/ablation and warmup; final test evaluation; reduced-data experiments.
- Other owners' MNIST and reverse-KD scripts/configs are unchanged. Existing supervised trainer calls and the original smoke checkpoint API are preserved.

## Mathematical contract shared with Ke

For temperature T, KD returns T² * KL(p_teacher || p_student), summed over classes and averaged over examples. Teacher probabilities are detached. Callers add CE with explicit coefficients; the function does not assume either CE+KD or (1-lambda)CE+lambda*KD weighting.

TCKD is the same KL on the binary distribution [target probability, total non-target probability]. NCKD is KL on the conditional distribution over the C-1 incorrect classes. Both are T²-scaled. Per example:

`classical_KD = TCKD + (1 - teacher_target_probability) * NCKD`

Full DKD returns `alpha*TCKD + beta*NCKD`, with coefficients required explicitly. CE is added separately and remains present for component ablations. The optional teacher trainer calls `loss_fn(student_logits, teacher_logits, labels)`; supervised callbacks still take two arguments. It sets the teacher to eval and requires_grad=False and evaluates it under no_grad.

We use logsumexp to aggregate non-target probability for TCKD, and remove target logits exactly for NCKD. The reference instead masks the target using a large finite constant. The implementations agree on ordinary logits; the log-space version also has finite values/gradients in the tested extreme-logit cases. There is no implicit warmup: the reference uses a 20-epoch DKD ramp, which a future runner must represent explicitly.

## Fixed upstream references

Reference revision: `a08d46f10d6102bd6e3f258ca5ac880b020ea259` of [MDistiller](https://github.com/megvii-research/mdistiller/tree/a08d46f10d6102bd6e3f258ca5ac880b020ea259).

- [CIFAR architecture](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/models/cifar/resnet.py): 32-channel stem, 64/128/256 stages, learned projection shortcuts, 8x8 pooling. State dict names/shapes match, while our forward returns logits only. At 100 classes: teacher 7,433,860 parameters, student 1,233,540.
- [Classical KD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/KD.py) and [DKD](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/distillers/DKD.py): reference loss definitions, scaling and reduction.
- [Transforms](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/mdistiller/dataset/cifar100.py): random crop with padding 4 and horizontal flip for training; fixed conversion/normalization for validation, using the same mean/std values.
- [Pair configuration](https://github.com/megvii-research/mdistiller/blob/a08d46f10d6102bd6e3f258ca5ac880b020ea259/configs/cifar100/dkd/res32x4_res8x4.yaml): proposed 240-epoch schedule, batch 64, SGD lr 0.05, momentum 0.9, weight decay 0.0005, decay at 150/180/210. These are reference settings, not an assertion that the team agreed them or that teacher baselines were trained with them.
- Retained upstream attribution/license: [third_party/mdistiller.LICENSE](../third_party/mdistiller.LICENSE). These are minimal project implementations, not a dependency on the upstream training framework.

Our held-out validation split differs from upstream's train/test usage. Published accuracies are not directly comparable without reporting this and other protocol deviations. In particular, an upstream teacher trained on all 50,000 training examples has seen our proposed validation images; it must not silently replace a teacher trained only on our training portion.

## Checks performed before real runs

Tests cover architecture sizes, forward/backward gradients, split determinism and disjointness, absence of test-set access, validation transforms, split overwrite protection, independent probability-based KD/DKD numerical/gradient checks, the exact KD decomposition, extreme logits, frozen teacher parameters/BatchNorm buffers, pilot limits/provenance, CPU epoch-boundary replay, runner interruption/resume, and rejection of incomplete real-run configs. They run on CPU without dataset downloads.

A local one-off reference comparison loaded our weights into the fixed upstream models and checked exact logits for both models. Float64 random logits gave loss differences below 2e-14 and maximum student-gradient differences below 8e-17 for KD/DKD. Reference code was downloaded only into ignored outputs/reference-mdistiller, and is not required by tests. The local parity report is retained there; no reference network calls occur during tests.

The bounded real-data pilot results and actual environment, when available, are recorded separately in docs/cifar100_week1_status.md. Full baseline training must not be marked complete from a pilot.
