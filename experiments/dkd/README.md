# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [CIFAR-100 guide](../../docs/cifar100.md) for config status, loss definitions, entry points, teacher handoff and evidence. The user confirmed joint agreement and authorized local seed-42 Teacher CE then Student CE on 2026-11-06; bounded development checks remain separate.

DZH's [week-two handoff](../../docs/cifar100.md#第二周dzh-与-nk-的对接) aligns
CE, NK's Table 1 KD control and Full DKD, and provides a recipient-side teacher
verification command. The approved CE configuration is baseline_agreed_s42.yaml;
complete teacher/baseline results and actual teacher sharing remain pending.
KD/DKD start still requires a complete accepted teacher and an explicit quality
threshold. Development timing runs are not formal results. NK's component
candidates remain in PR #9 until reviewed.
