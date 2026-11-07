# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [CIFAR-100 guide](../../docs/cifar100.md) for config status, loss definitions, entry points, teacher handoff and evidence. The user confirmed joint agreement and authorized local seed-42 Teacher CE then Student CE on 2026-11-06; bounded development checks remain separate.

DZH's [week-two handoff](../../docs/cifar100.md#第二周dzh-与-nk-的对接) aligns
CE, NK's Table 1 KD control and Full DKD, and provides a recipient-side teacher
verification command. The approved CE configuration is baseline_agreed_s42.yaml;
both approved seed-42 CE runs have completed 240 epochs. Their best checkpoints
were reloaded on the full 5k validation split: teacher 78.52% (epoch 209), student
71.50% (epoch 189), with the recorded accuracy/CE reproduced exactly. The
[validated summary](../../results/cifar100_ce_validation_s42_20261107.csv) reports
validation accuracy, parameters and the documented inference-FLOPs convention.

The teacher's quality threshold is **not yet jointly agreed**. The user explicitly
asks NK to inspect this open item in PR #10. A local handoff package and KD/Full DKD
candidate configurations are prepared; candidates stay provisional and formal
launches remain blocked. Checkpoint integrity and numerical revalidation do not
grant quality approval. Actual private sharing and NK's recipient-side acceptance
are pending. No teacher weights or raw logs are uploaded to Git.

This delivers the week-two engineering/first-seed CE stage for review. NK's
roadmap schedules first complete five-condition comparisons for Nov 10–16;
formal KD/DKD and repetitions remain future work. Development timing runs are not
formal results. NK's component candidates remain in PR #9 until reviewed.
